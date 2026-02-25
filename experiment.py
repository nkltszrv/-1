import os
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, TensorDataset
import matplotlib.pyplot as plt
from tqdm import tqdm
import csv
import logging
from datetime import datetime
from PIL import Image

# ====================== Конфигурация ======================
SEED = 42
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DATASET_ROOT = "./Cyrillic"
N_WAY = 5
K_SHOT = 5
Q_QUERY = 15
EPISODES_PER_EPOCH = 200
VAL_EPISODES = 100
EPOCHS = 50
LEARNING_RATE = 0.001
MARGIN = 1.0
EMBEDDING_DIM = 64
NUM_WORKERS = 0
RESULTS_BASE = "./results"

PRETRAIN_EPOCHS = 10
PRETRAIN_BATCH_SIZE = 32
PRETRAIN_LR = 0.01

timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
RESULTS_DIR = os.path.join(RESULTS_BASE, f"run_{timestamp}")
os.makedirs(RESULTS_DIR, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    handlers=[
        logging.FileHandler(os.path.join(RESULTS_DIR, 'experiment.log'), encoding='utf-8'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

set_seed(SEED)

# ====================== Функция обработки изображения ======================
def process_image_pil(image_path, target_size=(28, 28)):
    img = Image.open(image_path).convert('RGBA')
    background = Image.new('RGBA', img.size, (255, 255, 255, 255))
    composite = Image.alpha_composite(background, img)
    rgb_img = composite.convert('RGB')
    gray_img = rgb_img.convert('L')
    resized = gray_img.resize(target_size, Image.LANCZOS)
    arr = np.array(resized, dtype=np.float32) / 255.0
    return arr

# ====================== Кастомный датасет ======================
class ProcessedImageDataset(Dataset):
    def __init__(self, root):
        self.root = root
        self.classes = sorted([d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d))])
        self.class_to_idx = {cls: i for i, cls in enumerate(self.classes)}
        self.images = []
        self.labels = []

        logger.info("Старт предобработки изображений...")
        total_files = 0
        for cls in self.classes:
            class_path = os.path.join(root, cls)
            files = os.listdir(class_path)
            for fname in tqdm(files, desc=f"Класс {cls}"):
                fpath = os.path.join(class_path, fname)
                try:
                    arr = process_image_pil(fpath)
                    tensor = torch.tensor(arr).unsqueeze(0)  # [1, 28, 28]
                    self.images.append(tensor)
                    self.labels.append(self.class_to_idx[cls])
                    total_files += 1
                except Exception as e:
                    logger.warning(f"Ошибка обработки {fpath}: {e}")
        logger.info(f"Загружено {total_files} изображений из {len(self.classes)} классов.")
        self.images = torch.stack(self.images)   # [N, 1, 28, 28]
        self.labels = torch.tensor(self.labels)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.images[idx], self.labels[idx]

logger.info("Загрузка и обработка датасета")
full_dataset = ProcessedImageDataset(DATASET_ROOT)

# ====================== Разделение классов ======================
n_classes = len(full_dataset.classes)
all_classes = list(range(n_classes))
random.shuffle(all_classes)
train_classes_idx = all_classes[:20]
val_classes_idx = all_classes[20:27]
test_classes_idx = all_classes[27:]

logger.info(f"Train classes: {[full_dataset.classes[i] for i in train_classes_idx]}")
logger.info(f"Val classes: {[full_dataset.classes[i] for i in val_classes_idx]}")
logger.info(f"Test classes: {[full_dataset.classes[i] for i in test_classes_idx]}")

def build_class_indices(labels, class_indices):
    indices = {c: [] for c in class_indices}
    for idx, label in enumerate(labels):
        label_int = label.item()
        if label_int in class_indices:
            indices[label_int].append(idx)
    return indices

train_indices = build_class_indices(full_dataset.labels, train_classes_idx)
val_indices = build_class_indices(full_dataset.labels, val_classes_idx)
test_indices = build_class_indices(full_dataset.labels, test_classes_idx)

# ====================== Эпизодический Dataset ======================
class FewShotEpisodeDataset(Dataset):
    def __init__(self, class_indices, n_way, k_shot, q_query, episode_count, full_dataset):
        self.class_indices = class_indices
        self.n_way = n_way
        self.k_shot = k_shot
        self.q_query = q_query
        self.episode_count = episode_count
        self.full_dataset = full_dataset
        self.class_list = list(class_indices.keys())

    def __len__(self):
        return self.episode_count

    def __getitem__(self, idx):
        chosen_classes = random.sample(self.class_list, self.n_way)
        support_indices = []
        support_labels = []
        query_indices = []
        query_labels = []

        for label in chosen_classes:
            all_idx = self.class_indices[label]
            support_idx = random.sample(all_idx, self.k_shot)
            remaining = list(set(all_idx) - set(support_idx))
            if len(remaining) >= self.q_query:
                query_idx = random.sample(remaining, self.q_query)
            else:
                query_idx = random.choices(remaining, k=self.q_query)
            support_indices.extend(support_idx)
            support_labels.extend([label] * self.k_shot)
            query_indices.extend(query_idx)
            query_labels.extend([label] * self.q_query)

        support_images = self.full_dataset.images[support_indices]   # [total_support, 1, 28, 28]
        support_labels = torch.tensor(support_labels)
        query_images = self.full_dataset.images[query_indices]
        query_labels = torch.tensor(query_labels)
        return support_images, support_labels, query_images, query_labels

train_episodes = FewShotEpisodeDataset(train_indices, N_WAY, K_SHOT, Q_QUERY, EPISODES_PER_EPOCH, full_dataset)
val_episodes = FewShotEpisodeDataset(val_indices, N_WAY, K_SHOT, Q_QUERY, VAL_EPISODES, full_dataset)

# ====================== Модель энкодера ======================
class Encoder(nn.Module):
    def __init__(self, embedding_dim=64):
        super().__init__()
        self.conv1 = nn.Sequential(
            nn.Conv2d(1, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(64, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )
        self.conv3 = nn.Sequential(
            nn.Conv2d(64, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )
        self.conv4 = nn.Sequential(
            nn.Conv2d(64, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )
        self.adaptive_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(64, embedding_dim)
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d) or isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.conv4(x)
        x = self.adaptive_pool(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return x

# ====================== Предобучение энкодера ======================
def pretrain_encoder(encoder, epochs=PRETRAIN_EPOCHS):
    logger.info("Начинаем предобучение энкодера на train классах...")
    train_idxs = []
    train_labels = []
    for label in train_classes_idx:
        train_idxs.extend(train_indices[label])
        train_labels.extend([label] * len(train_indices[label]))

    train_images = full_dataset.images[train_idxs]
    train_labels = torch.tensor(train_labels)

    pretrain_dataset = TensorDataset(train_images, train_labels)
    pretrain_loader = DataLoader(pretrain_dataset, batch_size=PRETRAIN_BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS)

    classifier = nn.Linear(EMBEDDING_DIM, len(train_classes_idx)).to(DEVICE)
    optimizer = optim.Adam(list(encoder.parameters()) + list(classifier.parameters()), lr=PRETRAIN_LR)
    criterion = nn.CrossEntropyLoss()

    weights_before = [p.clone().detach().cpu() for p in encoder.parameters()]

    encoder.train()
    for epoch in range(epochs):
        total_loss = 0.0
        correct = 0
        total = 0
        for batch_idx, (imgs, labels) in enumerate(pretrain_loader):
            imgs = imgs.to(DEVICE)
            labels = labels.to(DEVICE)
            local_labels = torch.tensor([train_classes_idx.index(l.item()) for l in labels], device=DEVICE)
            emb = encoder(imgs)
            logits = classifier(emb)
            loss = criterion(logits, local_labels)
            optimizer.zero_grad()
            loss.backward()

            if epoch == 0 and batch_idx == 0:
                total_norm = 0.0
                for p in encoder.parameters():
                    if p.grad is not None:
                        total_norm += p.grad.norm().item()
                logger.info(f"  Gradient norm (pretrain, first batch): {total_norm:.6f}")

            optimizer.step()
            total_loss += loss.item() * len(imgs)
            pred = logits.argmax(dim=1)
            correct += (pred == local_labels).sum().item()
            total += len(imgs)
        acc = correct / total
        logger.info(f"Предобучение эпоха {epoch+1}: loss = {total_loss/total:.4f}, acc = {acc:.4f}")

    weights_after = [p.clone().detach().cpu() for p in encoder.parameters()]
    total_diff = sum((w1 - w2).norm().item() for w1, w2 in zip(weights_before, weights_after))
    logger.info(f"Изменение весов после предобучения: {total_diff:.6f}")
    logger.info("Предобучение завершено.")
    return encoder

# ====================== Функции потерь ======================
def prototypical_softmax_loss(support_emb, support_labels, query_emb, query_labels, debug=False):
    unique_labels = torch.unique(support_labels)
    unique_labels = unique_labels.sort()[0]
    prototypes = []
    for label in unique_labels:
        mask = support_labels == label
        proto = support_emb[mask].mean(0)
        prototypes.append(proto)
    prototypes = torch.stack(prototypes)
    label_to_idx = {lab.item(): i for i, lab in enumerate(unique_labels)}
    mapped_query_labels = torch.tensor([label_to_idx[l.item()] for l in query_labels], device=query_labels.device)

    dists = torch.cdist(query_emb, prototypes) ** 2
    logits = -dists

    if debug:
        print("\n[DEBUG Softmax]")
        print("  unique_labels:", unique_labels.cpu().numpy())
        print("  mapped_query_labels:", mapped_query_labels.cpu().numpy())
        print("  prototypes mean/std: {:.4f}/{:.4f}".format(prototypes.mean().item(), prototypes.std().item()))
        print("  dists mean/std: {:.4f}/{:.4f}".format(dists.mean().item(), dists.std().item()))
        print("  logits mean/std: {:.4f}/{:.4f}".format(logits.mean().item(), logits.std().item()))
        print("  softmax probs (first 3 queries):\n", F.softmax(logits, dim=1)[:3].cpu().detach().numpy())

    loss = F.cross_entropy(logits, mapped_query_labels)
    return loss

def triplet_loss(support_emb, support_labels, query_emb, query_labels, margin=MARGIN, debug=False):
    unique_labels = torch.unique(support_labels)
    prototypes = []
    for label in unique_labels:
        mask = support_labels == label
        proto = support_emb[mask].mean(0)
        prototypes.append(proto)
    prototypes = torch.stack(prototypes)
    label_to_idx = {lab.item(): i for i, lab in enumerate(unique_labels)}

    total_loss = 0.0
    count = 0
    pos_dists = []
    neg_dists = []
    for i, query in enumerate(query_emb):
        anchor = query
        pos_idx = label_to_idx[query_labels[i].item()]
        pos = prototypes[pos_idx]
        dists_to_all = torch.cdist(anchor.unsqueeze(0), prototypes).squeeze()
        neg_mask = torch.ones(len(prototypes), dtype=torch.bool, device=prototypes.device)
        neg_mask[pos_idx] = False
        neg_dists_all = dists_to_all[neg_mask]
        if len(neg_dists_all) == 0:
            continue
        hardest_neg_idx = neg_dists_all.argmin()
        neg_indices = torch.arange(len(prototypes), device=prototypes.device)[neg_mask]
        neg = prototypes[neg_indices[hardest_neg_idx]]

        pos_dist = (anchor - pos).pow(2).sum()
        neg_dist = (anchor - neg).pow(2).sum()
        loss_i = torch.clamp(pos_dist - neg_dist + margin, min=0.0)
        total_loss += loss_i
        count += 1
        if debug:
            pos_dists.append(pos_dist.item())
            neg_dists.append(neg_dist.item())

    if debug and count > 0:
        print("\n[DEBUG Triplet]")
        print("  number of triplets:", count)
        print("  average positive dist:", np.mean(pos_dists) if pos_dists else 0)
        print("  average negative dist (hardest):", np.mean(neg_dists) if neg_dists else 0)

    return total_loss / count if count > 0 else torch.tensor(0.0, device=query_emb.device)

def contrastive_loss(support_emb, support_labels, query_emb, query_labels, margin=MARGIN, debug=False):
    unique_labels = torch.unique(support_labels)
    prototypes = []
    for label in unique_labels:
        mask = support_labels == label
        proto = support_emb[mask].mean(0)
        prototypes.append(proto)
    prototypes = torch.stack(prototypes)
    label_to_idx = {lab.item(): i for i, lab in enumerate(unique_labels)}

    total_loss = 0.0
    n_pairs = 0
    pos_dists = []
    neg_dists = []
    for i, query in enumerate(query_emb):
        anchor = query
        pos_idx = label_to_idx[query_labels[i].item()]
        pos = prototypes[pos_idx]
        pos_dist = (anchor - pos).pow(2).sum()
        total_loss += pos_dist
        n_pairs += 1
        if debug:
            pos_dists.append(pos_dist.item())

        for j, proto in enumerate(prototypes):
            if j == pos_idx:
                continue
            neg_dist = (anchor - proto).pow(2).sum()
            total_loss += torch.clamp(margin - neg_dist, min=0.0) ** 2
            n_pairs += 1
            if debug:
                neg_dists.append(neg_dist.item())

    if debug:
        print("\n[DEBUG Contrastive]")
        print("  average positive dist:", np.mean(pos_dists) if pos_dists else 0)
        print("  average negative dist:", np.mean(neg_dists) if neg_dists else 0)
        print("  number of pairs:", n_pairs)

    return total_loss / n_pairs if n_pairs > 0 else torch.tensor(0.0, device=query_emb.device)

def compute_accuracy(support_emb, support_labels, query_emb, query_labels):
    unique_labels = torch.unique(support_labels)
    prototypes = []
    for label in unique_labels:
        mask = support_labels == label
        proto = support_emb[mask].mean(0)
        prototypes.append(proto)
    prototypes = torch.stack(prototypes)
    dists = torch.cdist(query_emb, prototypes) ** 2
    preds = torch.argmin(dists, dim=1)
    label_map = {i: label.item() for i, label in enumerate(unique_labels)}
    pred_labels = torch.tensor([label_map[i.item()] for i in preds], device=preds.device)
    acc = (pred_labels == query_labels).float().mean()
    return acc

# ====================== Обучение модели  ======================
def train_model(loss_fn_name, train_loader, val_loader, encoder):
    logger.info(f"\n=== Training with {loss_fn_name} loss ===")
    encoder.train()
    optimizer = optim.Adam(encoder.parameters(), lr=LEARNING_RATE)

    train_acc_history = []
    val_acc_history = []
    best_val_acc = 0.0

    for epoch in range(1, EPOCHS + 1):
        encoder.train()
        total_loss = 0.0
        train_acc = 0.0
        for batch_idx, batch in enumerate(tqdm(train_loader, desc=f"Epoch {epoch} train", leave=False)):
            # batch содержит support_images, support_labels, query_images, query_labels
            # из-за batch_size=1 они имеют лишнюю размерность, убираем её
            support_imgs, support_labels, query_imgs, query_labels = batch
            support_imgs = support_imgs.squeeze(0).to(DEVICE)   # [n_way*k_shot, 1, 28, 28]
            support_labels = support_labels.squeeze(0).to(DEVICE)
            query_imgs = query_imgs.squeeze(0).to(DEVICE)
            query_labels = query_labels.squeeze(0).to(DEVICE)

            support_emb = encoder(support_imgs)
            query_emb = encoder(query_imgs)

            debug = (epoch == 1 and batch_idx == 0)

            if loss_fn_name == "softmax":
                loss = prototypical_softmax_loss(support_emb, support_labels, query_emb, query_labels, debug=debug)
            elif loss_fn_name == "triplet":
                loss = triplet_loss(support_emb, support_labels, query_emb, query_labels, debug=debug)
            elif loss_fn_name == "contrastive":
                loss = contrastive_loss(support_emb, support_labels, query_emb, query_labels, debug=debug)
            else:
                raise ValueError("Unknown loss")

            optimizer.zero_grad()
            loss.backward()

            if debug:
                total_norm = 0.0
                for p in encoder.parameters():
                    if p.grad is not None:
                        total_norm += p.grad.norm().item()
                print("  Gradient norm:", total_norm)

            optimizer.step()

            total_loss += loss.item()
            with torch.no_grad():
                acc = compute_accuracy(support_emb, support_labels, query_emb, query_labels)
                train_acc += acc.item()

        train_acc /= len(train_loader)
        train_acc_history.append(train_acc)

        # Валидация
        encoder.eval()
        val_acc = 0.0
        with torch.no_grad():
            for batch in tqdm(val_loader, desc=f"Epoch {epoch} val", leave=False):
                support_imgs, support_labels, query_imgs, query_labels = batch
                support_imgs = support_imgs.squeeze(0).to(DEVICE)
                support_labels = support_labels.squeeze(0).to(DEVICE)
                query_imgs = query_imgs.squeeze(0).to(DEVICE)
                query_labels = query_labels.squeeze(0).to(DEVICE)

                support_emb = encoder(support_imgs)
                query_emb = encoder(query_imgs)
                acc = compute_accuracy(support_emb, support_labels, query_emb, query_labels)
                val_acc += acc.item()
        val_acc /= len(val_loader)
        val_acc_history.append(val_acc)

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(encoder.state_dict(), os.path.join(RESULTS_DIR, f"best_encoder_{loss_fn_name}.pth"))

        logger.info(f"Epoch {epoch:2d} | Loss: {total_loss/len(train_loader):.4f} | Train Acc: {train_acc:.4f} | Val Acc: {val_acc:.4f}")

    # Сохраняем историю
    history_file = os.path.join(RESULTS_DIR, f"{loss_fn_name}_history.csv")
    with open(history_file, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "train_accuracy", "val_accuracy"])
        for epoch, (tr_acc, val_acc) in enumerate(zip(train_acc_history, val_acc_history), start=1):
            writer.writerow([epoch, tr_acc, val_acc])

    logger.info(f"History saved to {history_file}")
    return train_acc_history, val_acc_history, best_val_acc

# ====================== Основной блок ======================
if __name__ == '__main__':
    train_loader = DataLoader(train_episodes, batch_size=1, shuffle=False, num_workers=NUM_WORKERS)
    val_loader = DataLoader(val_episodes, batch_size=1, shuffle=False, num_workers=NUM_WORKERS)

    # Проверка одного эпизода
    logger.info("Проверка эпизода...")
    sample_batch = next(iter(train_loader))
    s_img, s_lbl, q_img, q_lbl = sample_batch
    s_img = s_img.squeeze(0)
    s_lbl = s_lbl.squeeze(0)
    q_img = q_img.squeeze(0)
    q_lbl = q_lbl.squeeze(0)
    logger.info(f"Support labels: {s_lbl.tolist()}")
    logger.info(f"Query labels: {q_lbl.tolist()}")
    logger.info(f"Unique support: {torch.unique(s_lbl).tolist()}")
    logger.info(f"Unique query: {torch.unique(q_lbl).tolist()}")
    assert set(s_lbl.tolist()) == set(q_lbl.tolist()), "Классы support и query не совпадают!"

    img_sample = s_img[0]
    logger.info(f"  Изображение: min={img_sample.min():.4f}, max={img_sample.max():.4f}, mean={img_sample.mean():.4f}")
    plt.imshow(img_sample.squeeze().cpu(), cmap='gray')
    plt.title(f'Пример изображения (класс {s_lbl[0].item()})')
    plt.savefig(os.path.join(RESULTS_DIR, 'sample_image.png'))
    plt.show()

    test_encoder = Encoder(embedding_dim=EMBEDDING_DIM).to(DEVICE)
    test_encoder.eval()
    with torch.no_grad():
        s_emb = test_encoder(s_img.to(DEVICE))
        q_emb = test_encoder(q_img.to(DEVICE))
    logger.info(f"Случайный энкодер: support emb mean={s_emb.mean().item():.4f}, std={s_emb.std().item():.4f}")
    logger.info(f"Случайный энкодер: query emb mean={q_emb.mean().item():.4f}, std={q_emb.std().item():.4f}")

    # Предобучение
    pretrained_encoder = Encoder(embedding_dim=EMBEDDING_DIM).to(DEVICE)
    pretrained_encoder = pretrain_encoder(pretrained_encoder)

    loss_names = ["softmax", "triplet", "contrastive"]
    results = {}
    best_accuracies = {}

    for loss_name in loss_names:
        set_seed(SEED)
        encoder_copy = Encoder(embedding_dim=EMBEDDING_DIM).to(DEVICE)
        encoder_copy.load_state_dict(pretrained_encoder.state_dict())
        train_acc, val_acc, best_val = train_model(loss_name, train_loader, val_loader, encoder_copy)
        results[loss_name] = (train_acc, val_acc)
        best_accuracies[loss_name] = best_val

    # Построение графиков
    plt.figure(figsize=(15, 5))
    for i, loss_name in enumerate(loss_names):
        plt.subplot(1, 3, i+1)
        train_acc, val_acc = results[loss_name]
        epochs = range(1, len(train_acc)+1)
        plt.plot(epochs, train_acc, label='Train')
        plt.plot(epochs, val_acc, label='Validation')
        plt.title(f'{loss_name.capitalize()} loss')
        plt.xlabel('Epoch')
        plt.ylabel('Accuracy')
        plt.legend()
        plt.grid(True)
    plt.tight_layout()
    plot_path = os.path.join(RESULTS_DIR, 'loss_comparison.png')
    plt.savefig(plot_path, dpi=150)
    plt.show()
    logger.info(f"Plot saved to {plot_path}")

    summary_file = os.path.join(RESULTS_DIR, 'summary.csv')
    with open(summary_file, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(["loss_function", "best_val_accuracy", "final_val_accuracy (last 10 avg)", "final_train_accuracy (last 10 avg)"])
        for loss_name in loss_names:
            train_acc, val_acc = results[loss_name]
            last10_val = np.mean(val_acc[-10:]) if len(val_acc) >= 10 else np.mean(val_acc)
            last10_train = np.mean(train_acc[-10:]) if len(train_acc) >= 10 else np.mean(train_acc)
            writer.writerow([loss_name, f"{best_accuracies[loss_name]:.4f}", f"{last10_val:.4f}", f"{last10_train:.4f}"])
    logger.info(f"Summary saved to {summary_file}")

    plt.figure(figsize=(10, 6))
    for loss_name in loss_names:
        _, val_acc = results[loss_name]
        plt.plot(range(1, len(val_acc)+1), val_acc, label=loss_name.capitalize())
    plt.title('Сравнение валидационной точности')
    plt.xlabel('Epoch')
    plt.ylabel('Validation Accuracy')
    plt.legend()
    plt.grid(True)
    comparison_plot = os.path.join(RESULTS_DIR, 'validation_comparison.png')
    plt.savefig(comparison_plot, dpi=150)
    plt.show()
    logger.info(f"Comparison plot saved to {comparison_plot}")

    logger.info("Эксперимент завершён.")
