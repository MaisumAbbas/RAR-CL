import os
import random
import torch
from torch.utils.data import Dataset
import cv2
from torchvision import transforms

class HockeyFightDataset(Dataset):
    def __init__(self, root_dir=None, transform=None, frames_per_video=8, train=True, split_ratio=0.8, seed=42, subset=None):
        """Hockey video dataset.

        Args:
            root_dir: directory containing video files (if subset not provided).
            transform: torchvision transform to apply per-frame.
            frames_per_video: number of frames to sample per video.
            train: whether to use train split (unused when subset contains pre-split lists).
            split_ratio: fraction to use for training when splitting root_dir listing.
            seed: random seed for shuffling/sampling.
            subset: optional iterable of video paths or filenames to use instead of scanning root_dir.
        """
        self.root_dir = root_dir
        self.transform = transform
        self.frames_per_video = frames_per_video

        random.seed(seed)

        # If a subset is provided, use those paths (resolve relative names against root_dir when possible)
        if subset is not None:
            resolved = []
            for p in subset:
                if os.path.isabs(p) or os.path.exists(p):
                    resolved.append(p)
                elif root_dir is not None:
                    resolved.append(os.path.join(root_dir, p))
                else:
                    # leave as-is (caller must provide usable paths)
                    resolved.append(p)
            all_videos = list(resolved)
        else:
            all_videos = [os.path.join(root_dir, f) for f in os.listdir(root_dir)
                          if f.lower().endswith(('.mp4', '.avi', '.mov'))]

        # Automatically label videos by filename (assuming names like fight_x.mp4, nonfight_x.avi)
        self.video_paths = []
        self.labels = []
        for path in all_videos:
            label = 1 if 'fight' in os.path.basename(path).lower() else 0
            self.video_paths.append(path)
            self.labels.append(label)

        # If a subset was provided by the caller, treat it as the final
        # dataset for this object and skip internal train/test splitting.
        # This avoids accidental re-splitting which can cause overlap/leakage.
        if subset is not None:
            # self.video_paths and self.labels were already populated above from 'all_videos'
            # ensure they are lists
            self.video_paths = list(self.video_paths)
            self.labels = list(self.labels)
        else:
            # Shuffle and split when dataset is constructed from a root_dir
            combined = list(zip(self.video_paths, self.labels))
            random.shuffle(combined)
            split_idx = int(len(combined) * split_ratio)
            train_data = combined[:split_idx]
            test_data = combined[split_idx:]
            selected = train_data if train else test_data
            # selected might be empty -> make sure video_paths and labels are lists
            if len(selected) > 0:
                self.video_paths, self.labels = zip(*selected)
                self.video_paths = list(self.video_paths)
                self.labels = list(self.labels)
            else:
                self.video_paths, self.labels = [], []

        # Default transform if not provided
        if self.transform is None:
            self.transform = transforms.Compose([
                transforms.ToPILImage(),
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
            ])

    def __len__(self):
        return len(self.video_paths)

    def __getitem__(self, idx):
        # Defensive: always return (tensor, label) and never an empty element
        # Early bounds check to avoid IndexError when idx is out of range
        if not isinstance(self.video_paths, (list, tuple)) or idx < 0 or idx >= len(self.video_paths):
            print(f"⚠️ __getitem__ received out-of-range idx={idx}; returning zero tensor")
            return torch.zeros(3, 224, 224), torch.tensor(0, dtype=torch.long)

        try:
            video_path = self.video_paths[idx]
            label = self.labels[idx]

            cap = cv2.VideoCapture(video_path)
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            if total_frames <= 0:
                cap.release()
                # return a blank image if corrupted video (match default transform size)
                return torch.zeros(3, 224, 224), torch.tensor(int(label), dtype=torch.long)

            frame_indices = sorted(random.sample(range(total_frames), min(self.frames_per_video, total_frames)))
            frames = []

            for fi in frame_indices:
                cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
                ret, frame = cap.read()
                if ret and frame is not None:
                    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    try:
                        frames.append(self.transform(frame))
                    except Exception:
                        # transform failed for this frame, skip it
                        continue
            cap.release()

            if len(frames) == 0:
                # fallback if video cannot be read at all
                print(f"⚠️ Skipping empty/corrupted video: {video_path}")
                video_tensor = torch.zeros(3, 224, 224)
            else:
                # stack and average over time -> ensure float tensor
                video_tensor = torch.stack(frames).mean(dim=0).float()

            return video_tensor, torch.tensor(int(label), dtype=torch.long)
        except Exception as e:
            # Catch-all: return a zero tensor and a dummy label to avoid DataLoader collate errors
            # Avoid indexing into video_paths when idx might be out of range
            bad_path = '<unknown>'
            if isinstance(self.video_paths, (list, tuple)) and 0 <= idx < len(self.video_paths):
                bad_path = self.video_paths[idx]
            print(f"⚠️ Exception reading video {bad_path}: {e}")
            return torch.zeros(3, 224, 224), torch.tensor(0, dtype=torch.long)

