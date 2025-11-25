import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.datasets import CIFAR10
from transformers import ViTForImageClassification
import deepspeed
import argparse
import warnings
import wandb  # WandB 추가

# 경고 무시
warnings.filterwarnings("ignore")

# 1. DeepSpeed 실행 인자 파싱 (필수)
parser = argparse.ArgumentParser()
parser.add_argument('--local_rank', type=int, default=-1)
parser = deepspeed.add_config_arguments(parser)
args = parser.parse_args()

deepspeed.init_distributed()

# WandB 초기화 (rank 0에서만)
if args.local_rank == 0:
    wandb.init(project="vit-large-training", 
               name="deepspeed-vit-large", 
                entity="im71721-dankook-university",
                config={
                    "batch_size_per_gpu": 8,
                    "gradient_accumulation_steps": 4,
                    "epochs": 2,
                    "lr": 1e-4
                })

# 2. 데이터셋 및 전처리
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

# 멀티 프로세스 환경에서 데이터 다운로드 충돌 방지
if args.local_rank != -1:
    torch.distributed.barrier()

train_dataset = CIFAR10(root='./data', train=True, download=True, transform=transform)

# 3. 모델 로드
model_name = "google/vit-large-patch16-224"
model = ViTForImageClassification.from_pretrained(
    model_name, 
    num_labels=10, 
    ignore_mismatched_sizes=True,
    use_safetensors=True 
)
# ★★★ [핵심 1] 메모리 절약 치트키: Gradient Checkpointing ★★★
# 이거 없으면 8GB에서 간당간당할 수 있음
model.gradient_checkpointing_enable()

# 4. DeepSpeed 설정 (8GB 1-GPU 맞춤형)
# 목표: 실제 학습 효과는 Batch 32를 내고 싶음
# 전략: GPU에는 8개만 올리고(Micro Batch), 4번 참았다가 업데이트(Accumulation) => 8 * 4 = 32
BATCH_SIZE_PER_GPU = 8

ds_config = {
    "train_micro_batch_size_per_gpu": BATCH_SIZE_PER_GPU,
    "gradient_accumulation_steps": 4, # 8 * 4 = 32 (Target Batch Size)
    "steps_per_print": 10,
    "optimizer": {
        "type": "AdamW",
        "params": {
            "lr": 1e-4
        }
    },
    "fp16": {
        "enabled": True # [핵심 2] FP16 사용
    },
    "zero_optimization": {
        "stage": 2,
        "offload_optimizer": {
            "device": "cpu",     # ★★★ [핵심 3] CPU Offloading ★★★
            "pin_memory": True   # Optimizer 상태를 RAM으로 쫓아냄 (가장 중요)
        },
        "allgather_partitions": True,
        "allgather_bucket_size": 2e8,
        "reduce_scatter": True,
        "reduce_bucket_size": 2e8,
        "overlap_comm": True,
        "contiguous_gradients": True
    }
}

# DataLoader의 배치는 'Micro Batch Size'와 맞춰야 함
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE_PER_GPU, shuffle=True, num_workers=2)

# 5. DeepSpeed 초기화
model_engine, optimizer, _, _ = deepspeed.initialize(
    args=args,
    model=model,
    model_parameters=model.parameters(),
    config=ds_config
)

# 6. 학습 루프
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# model_engine 자체가 device 관리를 하므로 to(device) 생략 가능하지만 명시적으로 둠
criterion = nn.CrossEntropyLoss()

print(f"Start Training... (Rank: {args.local_rank})")

for epoch in range(2): # 테스트용 2 epoch
    model_engine.train()
    for step, (images, labels) in enumerate(train_loader):
        # 데이터를 현재 GPU로 이동 (model_engine.local_rank 사용 권장)
        images = images.to(model_engine.local_rank)
        labels = labels.to(model_engine.local_rank)
        
        # Forward
        outputs = model_engine(images)
        loss = criterion(outputs.logits, labels)
        
        # Backward & Step (DeepSpeed가 알아서 Accumulation 처리함)
        model_engine.backward(loss)
        model_engine.step()
        
        # VRAM 사용량 계산 (GB 단위)
        vram_used = torch.cuda.memory_allocated(model_engine.local_rank) / (1024 ** 3) if torch.cuda.is_available() else 0
        
        # WandB 로그 (rank 0에서만)
        if args.local_rank == 0:
            wandb.log({
                "epoch": epoch + 1,
                "step": step,
                "loss": loss.item(),
                "vram_used_gb": vram_used
            })
        
        # 로그 출력 (step은 micro batch 기준이라 자주 찍힘)
        if step % 100 == 0 and args.local_rank == 0:
            print(f"Epoch {epoch+1}, Step {step}, Loss: {loss.item()}, VRAM Used: {vram_used:.2f} GB")

# 모델 저장
if args.local_rank == 0:
    model_engine.save_checkpoint("./vit_large_checkpoint")
    print("Model saved successfully.")
    wandb.finish()  # WandB 종료