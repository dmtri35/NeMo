# Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import os
from argparse import ArgumentParser

import torch
from lightning.pytorch.loggers import TensorBoardLogger
from lightning.pytorch.profilers import PyTorchProfiler
from megatron.core.dist_checkpointing.validation import StrictHandling
from megatron.core.distributed import DistributedDataParallelConfig
from megatron.core.optimizer import OptimizerConfig

from nemo import lightning as nl
from nemo.collections import llm
from nemo.lightning.ckpt_utils import ckpt_to_context_subdir
from nemo.collections.llm.gpt.data import ChatDataModule, MockDataModule
from nemo.lightning.pytorch.callbacks.megatron_enable_experimental_callback import MegatronEnableExperimentalCallback
from nemo.collections.nlp.modules.common.tokenizer_utils import get_tokenizer
from nemo.lightning.pytorch.callbacks import ModelCheckpoint
from nemo.lightning.pytorch.optim import CosineAnnealingScheduler
from nemo.utils import logging

# Import LoRA for PEFT
try:
    from nemo.collections.llm.peft import LoRA
    LORA_AVAILABLE = True
except ImportError:
    LORA_AVAILABLE = False
    logging.warning("LoRA not available. Install with pip install nemo[peft]")

# Suppress lengthy HF warning
os.environ["TOKENIZERS_PARALLELISM"] = "false"

# Monkey-patch WrappedAdapterIO to add save_sharded_strategy property for ModelOpt compatibility
def _patch_wrapped_adapter_io():
    """Add save_sharded_strategy property to WrappedAdapterIO for ModelOpt checkpoint saving."""
    try:
        from nemo.lightning.pytorch.callbacks.peft import WrappedAdapterIO
        
        if not hasattr(WrappedAdapterIO, 'save_sharded_strategy'):
            def _get_save_sharded_strategy(self):
                """Delegate to underlying checkpoint_io for ModelOpt compatibility."""
                return self.checkpoint_io.save_sharded_strategy if hasattr(self.checkpoint_io, 'save_sharded_strategy') else None
            
            WrappedAdapterIO.save_sharded_strategy = property(_get_save_sharded_strategy)
            logging.debug("Patched WrappedAdapterIO with save_sharded_strategy property")
    except ImportError:
        pass  # WrappedAdapterIO not available, no patching needed

_patch_wrapped_adapter_io()


def get_args():
    """Parse the command-line arguments."""
    parser = ArgumentParser(
        description="""
            Script for training GPT models. Supports multiple modes:
            1. Pretrain: no additional arguments required
            2. SFT (Supervised Fine-Tuning): --use-chat-data required
            3. LoRA Fine-Tuning: --lora required (parameter-efficient fine-tuning)
            4. Distillation: --teacher_path required
            5. SFT Distillation: --use-chat-data and --teacher_path required
            
            Memory Optimizations:
            - Gradient Checkpointing: --recompute-granularity full --recompute-method uniform
            - Context Parallelism: --cp_size N (for long sequences)
            - LoRA: --lora (reduces memory vs full fine-tuning)
            """
    )
    parser.add_argument("--name", type=str, required=True, help="Experiment name")
    parser.add_argument(
        "--model_path",
        type=str,
        required=True,
        help="Path to NeMo 2 checkpoint. If only model_path is provided, the model will be trained (pretrain or SFT). If teacher_path is also provided, the model will be distilled.",
    )
    parser.add_argument(
        "--teacher_path",
        type=str,
        required=False,
        help="Path to NeMo 2 checkpoint to use as a distillation teacher. Will trigger distillation mode if provided.",
    )
    parser.add_argument("--kd_config", type=str, help="""Path to Knowledge-Distillation config file""")
    parser.add_argument("--tp_size", type=int, default=1, help="Tensor parallel size")
    parser.add_argument("--cp_size", type=int, default=1, help="Context parallel size")
    parser.add_argument("--pp_size", type=int, default=1, help="Pipeline parallel size")
    parser.add_argument("--num_layers_in_first_pipeline_stage", type=int, default=None, help="Number of layers in the first pipeline stage. If None, pipeline parallelism will default to evenly split layers.")
    parser.add_argument("--num_layers_in_last_pipeline_stage", type=int, default=None, help="Number of layers in the last pipeline stage. If None, pipeline parallelism will default to evenly split layers.")
    parser.add_argument("--ep_size", type=int, default=1, help="Expert parallel size")
    parser.add_argument("--etp_size", type=int, default=1, help="Expert tensor parallel size")
    parser.add_argument("--precision", type=str, default="bf16-mixed", help="Datatype for models and optimizer")
    parser.add_argument("--devices", type=int, default=1, help="Number of GPUs to use per node")
    parser.add_argument("--num_nodes", type=int, default=1, help="Number of nodes to use")
    parser.add_argument("--log_dir", type=str, required=True, help="Folder for logging and checkpoint saving")
    parser.add_argument("--max_steps", type=int, required=True, help="Number of global batches to process")
    parser.add_argument("--gbs", type=int, required=True, help="Global Batch Size")
    parser.add_argument("--mbs", type=int, required=True, help="Micro-batch Size")
    parser.add_argument(
        "--data_paths",
        nargs="+",
        help="List of tokenized data paths to load from. If using chat data, provide a single path.",
    )
    parser.add_argument("--split", type=str, default="99,1,0", help="Train,Val,Test ratios to split data")
    parser.add_argument("--index_mapping_dir", type=str, help="Folder to write cached data indices")
    parser.add_argument("--use-chat-data", action="store_true", help="Use chat data for fine-tuning.")
    parser.add_argument(
        "--chat-template-path",
        type=str,
        help="Path to Chat template .txt file to use for chat data. Only provide if overriding default chat template in HuggingFace tokenizer.",
    )
    parser.add_argument(
        "--use_mock_data", action="store_true", help="Use mock data instead of custom data in --data_paths"
    )
    parser.add_argument("--seq_length", type=int, required=True, help="Number of tokens per input sample")
    parser.add_argument(
        "--tokenizer",
        type=str,
        help="Name of tokenizer model to override default. Required if using chat data (--use-chat-data).",
    )
    parser.add_argument("--lr", type=float, default=1e-4, help="Base LR for Cosine-Annealing scheduler")
    parser.add_argument("--min_lr", type=float, default=1e-5, help="Minimum LR for Cosine-Annealing scheduler")
    parser.add_argument("--warmup_steps", type=int, default=50, help="Number of scheduler warmup steps")
    parser.add_argument("--val_check_interval", type=int, default=100, help="Validate + checkpoint every _ steps")
    parser.add_argument("--limit_val_batches", type=int, default=32, help="Number of batches per validation stage")
    parser.add_argument("--log_interval", type=int, default=10, help="Write to log every _ steps")
    parser.add_argument("--legacy_ckpt", action="store_true", help="Load ckpt saved with TE < 1.14")
    parser.add_argument("--num_workers", type=int, default=2, help="Number of workers for data loading")
    
    # Gradient/Activation Checkpointing arguments
    parser.add_argument("--recompute-granularity", type=str, default=None, 
                       choices=["full", "selective"], 
                       help="Activation recomputation granularity. 'full' recomputes entire layers, 'selective' recomputes only attention.")
    parser.add_argument("--recompute-method", type=str, default=None,
                       choices=["uniform", "block"],
                       help="Activation recomputation method. 'uniform' checkpoints evenly, 'block' checkpoints first N layers.")
    parser.add_argument("--recompute-num-layers", type=int, default=None,
                       help="Checkpoint chunk size for 'uniform' method (must divide evenly into total layers per pipeline stage), "
                            "or number of layers to checkpoint for 'block' method. Defaults to 1 for uniform if not specified. "
                            "Use 1 for maximum memory savings (checkpoint every layer).")
    parser.add_argument("--recompute-modules", nargs="+", type=str, default=["core_attn", "moe", "mlp"],
                       help="The submodules to recompute. "
                       'choices: "core_attn", "moe_act", "layernorm", "mla_up_proj", '
                       '         "mlp", "moe", "shared_experts". '
                       'default: ["core_attn", "moe", "mlp"].'
                       '"core_attn": recompute the core attention part of the transformer layer. '
                       '"moe_act": recompute the MoE MLP activation function. '
                       '"layernorm": recompute the input_layernorm and pre_mlp_layernorm. '
                       '"mla_up_proj": recompute the MLA up projection and RoPE applying parts.'
                       '"mlp": recompute the dense MLP layer.'
                       '"moe": recompute the MoE layer.'
                       '"shared_experts": recompute the shared experts in the MoE layer.'
                       '"moe_act", "layernorm", and "mla_up_proj" use output-discarding checkpointing, '
                       '"core_attn", "mlp", "moe", and "shared_experts" use normal checkpointing.')
    
    # LoRA/PEFT arguments
    parser.add_argument("--lora", action="store_true", help="Enable LoRA (Low-Rank Adaptation) for parameter-efficient fine-tuning")
    parser.add_argument("--lora-rank", type=int, default=32, help="LoRA rank/dimension (default: 32)")
    parser.add_argument("--lora-alpha", type=int, default=32, help="LoRA alpha scaling factor (default: 32)")
    parser.add_argument("--lora-dropout", type=float, default=0.0, help="LoRA dropout rate (default: 0.0)")
    parser.add_argument("--lora-target-modules", nargs="+", 
                       default=["linear_proj", "linear_q_proj", "linear_q_up_proj", "linear_kv_up_proj", "linear_q_down_proj", "linear_kv_down_proj", "linear_fc1", "linear_fc2"],
                       help="Target modules for LoRA"
                            "For DeepSeek-V3 MLA you may optionally include linear_q_down_proj linear_q_up_proj "
                            "linear_kv_down_proj linear_kv_up_proj linear_proj, but this requires extra validation. "
                            "For standard transformers the typical set is linear_qkv linear_proj linear_fc1 linear_fc2.")

    parser.add_argument("--fsdp", action="store_true", help="Enable FSDP (Fully Sharded Data Parallel) for training")
    
    # Profiling arguments
    parser.add_argument("--profile", action="store_true", help="Enable PyTorch profiler for performance analysis")
    parser.add_argument("--profile-dir", type=str, default=None, help="Directory to save profiler traces (default: log_dir/profile)")
    parser.add_argument("--profile-start-step", type=int, default=10, help="Step to start profiling (default: 10)")
    parser.add_argument("--profile-end-step", type=int, default=20, help="Step to end profiling (default: 20)")
    parser.add_argument("--profile-record-shapes", action="store_true", help="Record tensor shapes in profiler (adds overhead)")
    parser.add_argument("--profile-with-stack", action="store_true", help="Record stack traces in profiler (adds overhead)")
    parser.add_argument("--profile-with-flops", action="store_true", help="Estimate FLOPs in profiler")
    parser.add_argument("--profile-with-modules", action="store_true", help="Record module hierarchy in profiler")
    
    return parser.parse_args()


def _read_chat_template(template_path: str):
    # pylint: disable=C0116
    if not template_path:
        return None
    with open(template_path, 'r') as f:
        return f.read().strip()


if __name__ == "__main__":
    args = get_args()

    ## Initialize the strategy and trainer
    ddp_config_kwargs = dict(
        grad_reduce_in_fp32=False,
        check_for_nan_in_grad=True,
        average_in_collective=True,
        use_distributed_optimizer=True,
        use_megatron_fsdp=args.fsdp,
        overlap_grad_reduce=True,
        overlap_param_gather=True,
    )
    
    strategy = nl.MegatronStrategy(
        tensor_model_parallel_size=args.tp_size,
        pipeline_model_parallel_size=args.pp_size,
        num_layers_in_first_pipeline_stage=args.num_layers_in_first_pipeline_stage,
        num_layers_in_last_pipeline_stage=args.num_layers_in_last_pipeline_stage,
        context_parallel_size=args.cp_size,
        expert_model_parallel_size=args.ep_size,
        expert_tensor_parallel_size=args.etp_size,
        sequence_parallel=(args.tp_size > 1),
        fsdp="megatron" if args.fsdp else None,
        ddp=DistributedDataParallelConfig(**ddp_config_kwargs),
        ckpt_load_strictness=StrictHandling.LOG_ALL if args.legacy_ckpt else None,
    )
    
    ## Set up profiler if requested
    profiler = None
    if args.profile:
        profile_dir = args.profile_dir or os.path.join(args.log_dir, args.name, "profile")
        os.makedirs(profile_dir, exist_ok=True)
        
        logging.info(f"PyTorch Profiler enabled:")
        logging.info(f"  Profile directory: {profile_dir}")
        logging.info(f"  Profile steps: {args.profile_start_step} to {args.profile_end_step}")
        logging.info(f"  Record shapes: {args.profile_record_shapes}")
        logging.info(f"  With stack: {args.profile_with_stack}")
        logging.info(f"  With FLOPs: {args.profile_with_flops}")
        logging.info(f"  With modules: {args.profile_with_modules}")
        
        # Schedule: wait for start_step, then warmup 1 step, then active for (end-start) steps
        schedule = torch.profiler.schedule(
            wait=args.profile_start_step,
            warmup=1,
            active=args.profile_end_step - args.profile_start_step,
            repeat=1,
        )
        
        profiler = PyTorchProfiler(
            dirpath=profile_dir,
            filename="profile",
            export_to_chrome=True,
            record_shapes=args.profile_record_shapes,
            with_stack=args.profile_with_stack,
            with_flops=args.profile_with_flops,
            with_modules=args.profile_with_modules,
            schedule=schedule,
            on_trace_ready=torch.profiler.tensorboard_trace_handler(profile_dir),
            profile_memory=True,
        )
    
    trainer = nl.Trainer(
        devices=args.devices,
        num_nodes=args.num_nodes,
        max_steps=args.max_steps,
        enable_checkpointing=True,
        callbacks=[MegatronEnableExperimentalCallback()],
        log_every_n_steps=args.log_interval,
        val_check_interval=args.val_check_interval,
        limit_val_batches=args.limit_val_batches,
        strategy=strategy,
        accelerator="gpu",
        plugins=nl.MegatronMixedPrecision(
            precision=args.precision,
            params_dtype=torch.bfloat16 if "bf16" in args.precision else torch.float32,
            autocast_enabled=False,
            grad_reduce_in_fp32=False,
        ),
        profiler=profiler,
    )

    ## Set up dataset
    if not args.use_mock_data and not args.data_paths:
        raise ValueError("Must provide either custom dataset(s) in --data_paths or set --use_mock_data.")

    if args.use_mock_data:
        logging.warning("Using Mock Data for training!")
        data = MockDataModule(seq_length=args.seq_length, global_batch_size=args.gbs, micro_batch_size=args.mbs)
    elif args.use_chat_data:
        assert len(args.data_paths) == 1, "If using chat data, provide a single path."
        assert args.tokenizer is not None, "Tokenizer is required if using chat data."

        chat_template = _read_chat_template(args.chat_template_path)
        tokenizer = get_tokenizer(args.tokenizer, chat_template=chat_template)
        if '{% generation %}' not in tokenizer.tokenizer.chat_template:
            logging.warning(
                "The chat template does not contain a '{% generation %}' keyword, which will not produce proper assistant mask during training. Instead no tokens will be masked (all tokens contribute to the loss). See https://github.com/huggingface/transformers/pull/30650"
            )
        data = ChatDataModule(
            dataset_root=args.data_paths[0],
            seq_length=args.seq_length,
            tokenizer=tokenizer,
            global_batch_size=args.gbs,
            micro_batch_size=args.mbs,
            use_hf_tokenizer_chat_template=True,
            num_workers=args.num_workers,
        )
    else:
        data = llm.PreTrainingDataModule(
            paths=args.data_paths,
            seq_length=args.seq_length,
            global_batch_size=args.gbs,
            micro_batch_size=args.mbs,
            split=args.split,
            index_mapping_dir=args.index_mapping_dir,
            num_workers=args.num_workers,
        )

    ## Set up optimizer
    # Ensure lr is not None (required by Megatron optimizer)
    if args.lr is None or args.lr == 0:
        raise ValueError(f"Learning rate must be > 0, got: {args.lr}")
    
    optim_config = OptimizerConfig(
        optimizer="adam",
        lr=args.lr,
        min_lr=args.min_lr,  # Add min_lr to optimizer config for better compatibility
        bf16=("bf16" in args.precision),
        use_distributed_optimizer=True, 
        use_precision_aware_optimizer=True,
        main_params_dtype=torch.float32,
        main_grads_dtype=torch.bfloat16,
        exp_avg_dtype=torch.bfloat16,
        exp_avg_sq_dtype=torch.bfloat16,
    )
    if args.lora:
        logging.info("LoRA enabled: disabling distributed optimizer in both OptimizerConfig and DDPConfig")
    sched = CosineAnnealingScheduler(
        max_steps=args.max_steps,
        warmup_steps=args.warmup_steps,
        constant_steps=0,
        min_lr=args.min_lr,
    )
    optim = nl.MegatronOptimizerModule(optim_config, sched)

    ## Set up checkpointing and logging
    checkpoint_callback = ModelCheckpoint(
        monitor="val_loss",
        save_top_k=1,
        every_n_train_steps=args.val_check_interval,
    )
    logger = nl.NeMoLogger(
        name=args.name,
        log_dir=args.log_dir,
        ckpt=checkpoint_callback,
        tensorboard=TensorBoardLogger(os.path.join(args.log_dir, args.name)),
        update_logger_directory=False,
    )

    ## Set up resume and/or restore functionality
    resume = nl.AutoResume(
        resume_if_exists=False,
        resume_ignore_no_checkpoint=True,
        restore_config=nl.RestoreConfig(path=args.model_path),
    )

    ## Load and configure the model if using gradient checkpointing or LoRA
    # We need to modify model config before training starts when either feature is requested.
    model = args.model_path
    logging.info(f"Loading model from {args.model_path} to apply configuration overrides...")
    from nemo.lightning import io as nlio
    model = nlio.load_context(ckpt_to_context_subdir(args.model_path), subpath="model")

    if args.recompute_granularity:
        logging.info(
            f"Enabling gradient checkpointing: granularity={args.recompute_granularity}, "
            f"method={args.recompute_method}, num_layers={args.recompute_num_layers}"
        )
        model.config.recompute_granularity = args.recompute_granularity
        model.config.recompute_method = args.recompute_method
        if args.recompute_num_layers is not None:
            model.config.recompute_num_layers = args.recompute_num_layers
        elif args.recompute_method == 'uniform' and args.recompute_granularity == 'full':
            model.config.recompute_num_layers = 1
            logging.info("Using default recompute_num_layers=1 for uniform method")
        if args.recompute_modules is not None:
            model.config.recompute_modules = args.recompute_modules
            logging.info(f"Recompute modules: {model.config.recompute_modules}")

    ## Configure LoRA (Parameter-Efficient Fine-Tuning)
    lora_transform = None
    if args.lora:
        if not LORA_AVAILABLE:
            raise ImportError("LoRA is not available. Please install with: pip install nemo[peft]")
        
        logging.info(f"Enabling LoRA for DeepSeek-V3: rank={args.lora_rank}, alpha={args.lora_alpha}, "
                   f"dropout={args.lora_dropout}")
        logging.info(f"LoRA target modules (MLA layers): {args.lora_target_modules}")
        logging.info("Note: For optimal LoRA training on DeepSeek-V3, consider: "
                   "--lr 1e-4, sequence_parallel=True (enabled via tp_size>1)")
        
        lora_transform = LoRA(
            target_modules=args.lora_target_modules,
            dim=args.lora_rank,
            alpha=args.lora_alpha,
            dropout=args.lora_dropout,
        )

        model.config.cross_entropy_loss_fusion = False

    # performance optimizations
    # H100
    model.config.moe_token_dispatcher_type = "flex"
    model.config.moe_enable_deepep = True
    model.config.moe_shared_expert_overlap = False
    # Blackwell
    # model.config.moe_token_dispatcher_type = "alltoall"
    # model.config.moe_enable_deepep = False
    # model.config.moe_shared_expert_overlap = True

    # general performance optimizations
    model.config.moe_permute_fusion = True
    model.config.apply_rope_fusion = True

    if args.teacher_path:
        llm.distill(
            student_model_path=args.model_path,  # distill() expects path, not model object
            teacher_model_path=args.teacher_path,
            distillation_config_path=args.kd_config,
            data=data,
            trainer=trainer,
            log=logger,
            resume=resume,
            optim=optim,
            tokenizer=get_tokenizer(args.tokenizer) if args.tokenizer else None,
            model_transform=lora_transform,
        )
    else:
        llm.train(
            model=model,
            data=data,
            trainer=trainer,
            optim=optim,
            log=logger,
            resume=resume,
            tokenizer="data" if args.use_chat_data else "model",
            model_transform=lora_transform,
        )
