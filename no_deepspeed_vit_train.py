import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.datasets import CIFAR10
from transformers import ViTForImageClassification, ViTFeatureExtractor
import warnings
import wandb  # WandB 추가
warnings.filterwarnings("ignore")

# WandB 초기화
wandb.init(
    project="vit-large-training-no-deepspeed", 
    name="pytorch-vit-large", 
    entity="hails",  # 필요 시 변경
    config={
        "batch_size": 16,
        "epochs": 10,
        "lr": 1e-4
    }
)

# 데이터셋 및 전처리
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

train_dataset = CIFAR10(root='./data', train=True, download=True, transform=transform)
train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)

# ViT Large 모델 로드 (크기 불일치 무시)
model_name = "google/vit-large-patch16-224"
model = ViTForImageClassification.from_pretrained(
    model_name, 
    num_labels=10, 
    ignore_mismatched_sizes=True,
    use_safetensors=True 
)
feature_extractor = ViTFeatureExtractor.from_pretrained(model_name)

# 일반 PyTorch 설정
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.1)

# 학습 루프
criterion = nn.CrossEntropyLoss()

for epoch in range(10):  # 예시로 10 에폭
    model.train()
    for step, (images, labels) in enumerate(train_loader):
        images, labels = images.to(device), labels.to(device)
        
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs.logits, labels)
        loss.backward()
        optimizer.step()
        
        # VRAM 사용량 계산 (GB 단위)
        vram_used = torch.cuda.memory_allocated(device) / (1024 ** 3) if torch.cuda.is_available() else 0
        
        # WandB 로그
        wandb.log({
            "epoch": epoch + 1,
            "step": step,
            "loss": loss.item(),
            "vram_used_gb": vram_used
        })
    
    scheduler.step()
    
    print(f"Epoch {epoch+1}, Loss: {loss.item()}")

# 모델 저장
torch.save(model.state_dict(), "./vit_large_checkpoint.pth")

# WandB 종료
wandb.finish()