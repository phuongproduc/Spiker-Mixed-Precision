import os
import numpy as np
import tonic
import torch
from torch.utils.data import DataLoader

class Jitter:
	"""Dời spike thời gian ±max_shift timestep (tăng robustness)."""
	def __init__(self, max_shift=1):
		self.max_shift = max_shift
	def __call__(self, events):
		if len(events) == 0:
			return events
		shift = np.random.randint(-self.max_shift, self.max_shift + 1)
		if shift == 0:
			return events
		shifted = events.copy()
		shifted['t'] = np.clip(shifted['t'] + shift, 0, int(events['t'].max()))
		return shifted

class TimeWarp:
	"""Co/thrink khoảng thời gian theo factor ngẫu nhiên."""
	def __init__(self, scale_range=(0.8, 1.2)):
		self.scale_range = scale_range
	def __call__(self, events):
		if len(events) == 0:
			return events
		scale = np.random.uniform(*self.scale_range)
		t_max = int(events['t'].max())
		new_t = (events['t'].astype(float) * scale).astype(int)
		new_t = np.clip(new_t, 0, t_max)
		warped = events.copy()
		warped['t'] = new_t
		return warped

class RandomErasing:
	"""Xóa ngẫu nhiên một khoảng thời gian (timestep)."""
	def __init__(self, erase_prob=0.1, erase_len=5):
		self.erase_prob = erase_prob
		self.erase_len = erase_len
	def __call__(self, events):
		if len(events) == 0 or np.random.rand() > self.erase_prob:
			return events
		t = events['t']
		start = np.random.randint(0, 200 - self.erase_len)
		end = start + self.erase_len
		mask = ~((t >= start) & (t < end))
		return events[mask]

class ShdDL:

	def __init__(self, data_dir, transform = "default", download = True,
			num_steps = 100, augment = False):

		if transform == "default":
			# Transform SẠCH (dùng cho val/test)
			self.test_transform = tonic.transforms.Compose([
				tonic.transforms.ToFrame(
					sensor_size = tonic.datasets.hsd.SHD.sensor_size,
					n_time_bins = num_steps
				),
				Squeeze(dim = 1),
				ToFloatTensor()
			])
			# Transform TRAIN: thêm augmentation theo trục thời gian
			train_list = [
				Jitter(max_shift=1),
				TimeWarp(scale_range=(0.9, 1.1)),
				RandomErasing(erase_prob=0.05, erase_len=3),
				tonic.transforms.ToFrame(
					sensor_size = tonic.datasets.hsd.SHD.sensor_size,
					n_time_bins = num_steps
				),
				Squeeze(dim = 1),
				ToFloatTensor()
			]
			self.train_transform = tonic.transforms.Compose(train_list)
			self.transform = self.train_transform
		else:
			self.train_transform = transform
			self.test_transform = transform
			self.transform = transform

		self.num_cpu_cores = os.cpu_count()

		self.train_set = tonic.datasets.hsd.SHD(
				save_to		= data_dir,
				train		= True,
				transform	= self.train_transform
		)

		# Val set: CÙNG dữ liệu train (dùng cho speaker-disjoint split) NHƯNG
		# dùng transform SẠCH (không augmentation) để đánh giá trung thực.
		self.val_set = tonic.datasets.hsd.SHD(
				save_to		= data_dir,
				train		= True,
				transform	= self.test_transform
		)

		self.test_set = tonic.datasets.hsd.SHD(
				save_to		= data_dir,
				train		= False,
				transform	= self.test_transform
		)

	def load(self, train_drop_last = True, train_shuffle = True, test_drop_last
			= True, test_shuffle = True, batch_size = 64, num_workers = None):

		if not num_workers:
			num_workers = self.num_cpu_cores

		train_loader = DataLoader(self.train_set,
				batch_size	= batch_size,
				shuffle		= train_shuffle,
				num_workers	= num_workers,
				drop_last	= train_drop_last
		)

		test_loader = DataLoader(self.test_set,
				batch_size	= batch_size,
				shuffle		= test_shuffle,
				num_workers	= num_workers,
				drop_last	= test_drop_last)

		return train_loader, test_loader

class Squeeze:

	def __init__(self, dim):

		self.dim = dim

	def __call__(self, tensor):

		if tensor.shape[self.dim] == 1:
			return tensor.squeeze(self.dim)

		raise ValueError(f"Expected size 1 at dimension {self.dim}, but got"
				f"size {tensor.shape[self.dim]}.")

class ToFloatTensor:
    def __call__(self, array):
        return torch.tensor(array, dtype=torch.float32)
