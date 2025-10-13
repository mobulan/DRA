import os

import cv2
import matplotlib
import torch
from scipy.ndimage import zoom
from torchvision import transforms
from train import main


import torch
import torchvision.transforms.functional as TF
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

# --- Standard ImageNet Normalization Stats ---
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

def denormalize_image(tensor, mean=IMAGENET_MEAN, std=IMAGENET_STD):
	"""
	Reverses the normalization transformation.

	Args:
		tensor (torch.Tensor): Input tensor (shape: C, H, W). Assumes it was
							   normalized using the provided mean and std.
							   Values can be outside [0, 1] after this step.
		mean (list or tuple): The mean values used for normalization (per channel).
		std (list or tuple): The std values used for normalization (per channel).

	Returns:
		torch.Tensor: The denormalized tensor (still C, H, W).
	"""
	if not isinstance(tensor, torch.Tensor):
		raise TypeError("Input must be a torch.Tensor")
	if tensor.ndim != 3:
		raise ValueError("Input tensor must have 3 dimensions (C, H, W)")
	if tensor.shape[0] != len(mean) or tensor.shape[0] != len(std):
		raise ValueError(f"Tensor channels ({tensor.shape[0]}) must match length of mean ({len(mean)}) and std ({len(std)})")

	# Clone the tensor to avoid modifying the original input tensor
	denormalized_tensor = tensor.clone()

	# Ensure mean and std are tensors with the correct shape for broadcasting
	# Shape: (C, 1, 1) to operate on (C, H, W)
	mean = torch.tensor(mean, device=tensor.device).view(-1, 1, 1)
	std = torch.tensor(std, device=tensor.device).view(-1, 1, 1)

	# Apply the inverse normalization: tensor = (normalized_tensor * std) + mean
	denormalized_tensor.mul_(std).add_(mean)

	return denormalized_tensor


def tensor_to_rgb_image(tensor, clamp=True):
	"""
	Converts a denormalized image tensor (C, H, W) from [0.0, 1.0] range
	to a NumPy array (H, W, C) in [0, 255] uint8 format suitable for visualization.

	Args:
		tensor (torch.Tensor): Input tensor (C, H, W). Should ideally be the
							   output of denormalize_image or already be in the
							   approximate [0.0, 1.0] range.
		clamp (bool): If True, clamps tensor values to [0.0, 1.0] before converting
					  to prevent artifacts from values outside this range after
					  denormalization.

	Returns:
		np.ndarray: Image as a NumPy array (H, W, C) with dtype uint8.
	"""
	if not isinstance(tensor, torch.Tensor):
		raise TypeError("Input must be a torch.Tensor")
	if tensor.ndim != 3:
		raise ValueError("Input tensor must have 3 dimensions (C, H, W)")

	# Optional: Clamp values to [0.0, 1.0]
	# This is important because denormalization might result in values slightly
	# outside this range due to floating-point inaccuracies.
	if clamp:
		tensor = torch.clamp(tensor, 0.0, 1.0)

	# Convert tensor to PIL Image:
	# TF.to_pil_image handles:
	#   1. Moving tensor to CPU (if needed)
	#   2. Permuting dimensions from (C, H, W) to (H, W, C)
	#   3. Scaling values from [0.0, 1.0] to [0, 255]
	#   4. Converting data type to uint8
	pil_image = TF.to_pil_image(tensor)

	# Convert PIL Image to NumPy array
	numpy_image = np.array(pil_image)

	return numpy_image

# --- Example Usage ---

transform = transforms.Compose([
	transforms.Resize(256),
	transforms.CenterCrop(224),
	transforms.ToTensor(),
	transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])


def detensor_image(img):
	# 1. Create a dummy "normalized" tensor (e.g., from a dataloader)
	#    Replace this with your actual tensor
	dummy_normalized_tensor = img # Example shape

	# 2. Reverse the normalization
	denorm_tensor = denormalize_image(dummy_normalized_tensor, IMAGENET_MEAN, IMAGENET_STD)
	# At this point, denorm_tensor has values roughly in [0.0, 1.0] but potentially outside

	# 3. Convert the denormalized tensor to a viewable RGB NumPy array
	rgb_image_numpy = tensor_to_rgb_image(denorm_tensor, clamp=True)
	# rgb_image_numpy is now shape (224, 224, 3) and dtype uint8

	# 4. Visualize the result (optional)
	# print(f"Output image shape: {rgb_image_numpy.shape}, dtype: {rgb_image_numpy.dtype}")
	# print(f"Min pixel value: {rgb_image_numpy.min()}, Max pixel value: {rgb_image_numpy.max()}")


	plt.imsave(f'visual/{dataset}/image_ori.pdf',rgb_image_numpy)
	plt.imshow(rgb_image_numpy)
	plt.show()


def plot_attention(dataset):


	os.makedirs(f'visual/{dataset}', exist_ok=True)
	matplotlib.rcParams.update({'font.family': 'serif'})
	plt.rc('font', family='Times New Roman')
	matplotlib.rcParams.update({'mathtext.fontset': 'stix'})
	matplotlib.rcParams.update({'font.size': 15})

	path = f"output/DDRA/Base_to_New_16/Visualization 08-15_18-47/train_base/{dataset}/seed2"
	image, label = torch.load(os.path.join(path, 'image.pt')),torch.load(os.path.join(path, 'label.pt'),map_location='cpu')
	prompt, t_prompt = torch.load(os.path.join(path, 'prompts.pt')), torch.load(os.path.join(path, 't_prompts.pt'),map_location='cpu')


	text_channel_list = torch.load(os.path.join(path, 'text_channel_list.pt'),map_location='cpu')
	text_spatial_list = torch.load(os.path.join(path, 'text_spatial_list.pt'),map_location='cpu')
	text_mask = torch.load(os.path.join(path, 'text_mask.pt'),map_location='cpu')

	visual_channel_list = torch.load(os.path.join(path, 'visual_channel_list.pt'),map_location='cpu')
	visual_spatial_list = torch.load(os.path.join(path, 'visual_spatial_list.pt'),map_location='cpu')
	visual_mask = torch.load(os.path.join(path, 'visual_mask_list.pt'),map_location='cpu')
	visual_mask = torch.load(os.path.join(path, 'visual_mask_list.pt'),map_location='cpu')

	# print(image.shape, label.shape)

	image_i = 4
	# layer_i = 0
	#
	# # print(text_channel_list[layer_i].shape)
	# # print(text_spatial_list[layer_i].shape)
	# # print(text_mask[layer_i].shape)
	# #
	# # print(visual_channel_list[layer_i].shape)
	# # print(visual_spatial_list[layer_i].shape)
	# # print(visual_mask[layer_i].shape)
	#
	#
	# # B, N = index.shape
	# # dim_value = torch.arange(B).unsqueeze(0).expand(N, B)
	# # sort_value = x[inv_index.permute(1, 0), dim_value]
	#
	# text_spatial_list = torch.stack(text_spatial_list, dim=0).detach()
	# visual_spatial = torch.stack(visual_spatial_list, dim=0).detach()
	text_channel_list = torch.stack(text_channel_list, dim=0).detach()
	visual_channel_list = torch.stack(visual_channel_list, dim=0).detach()
	# # for i in range(16):
	# # image_i = i
	# sample_label = label[image_i]
	# print(prompt[sample_label])
	# len_cls = len(prompt[sample_label].split(' '))-4
	# print(len_cls)
	# # print(t_prompt[sample_label])
	# color_list = []
	# color_list.append('tab:red')  # 添加 1 个 'tab:red'
	# color_list.extend(['tab:blue'] * 4)  # 添加 4 个 'tab:blue'
	# color_list.extend(['tab:orange'] * len_cls)  # 添加 len_cls 个 'tab:orange'
	# color_list.append('tab:brown')  # 添加 1 个 'tab:brown'
	# color_list.append('tab:red')  # 添加 1 个 'tab:red'
	# color_list.extend(['tab:gray'] * 99)  # 添加 99 个 'tab:gray'
	# # 在所有元素添加完毕后进行截断
	# color_list = color_list[:77]
	#
	# text_score = text_spatial_list.mean(0)[image_i].detach()
	# plt.bar(torch.arange(len(text_score)), text_score, lw=1,color=color_list,alpha=0.8)
	# plt.xlim([-1,len(text_score)])
	# plt.ylim([0,0.07])
	# plt.tight_layout()
	# plt.savefig(f'visual/{dataset}/text_score.pdf')
	# plt.show()
	#
	# text_score = text_spatial_list.mean(0)[image_i].detach()
	# plt.bar(torch.arange(10), text_score[:10], lw=1,edgecolor='black',color=color_list,alpha=0.8)
	# plt.xlim([-1,10])
	# plt.ylim([0,0.07])
	# plt.tight_layout()
	# plt.savefig(f'visual/{dataset}/text_score_big.pdf')
	# plt.show()
	#
	#
	# index = torch.argsort(text_score,descending=True)
	# t=0
	# for n,v in zip([20,19,19,19],[1,0.8,0.6,0.4]):
	# 	text_score[index[t:t+n]] = v
	# 	t = t+n
	# plt.bar(torch.arange(len(text_score)), text_score,lw=1,color=color_list,alpha=0.8)
	# plt.ylim([0,1.1])
	# plt.xlim([-1,len(text_score)])
	# plt.tight_layout()
	# plt.savefig(f'visual/{dataset}/text_rank.pdf')
	# plt.show()

	plt.figure(figsize=(8,6))
	print(len(text_channel_list))
	text_channel_list = text_channel_list[:, image_i]
	text_channel_list = min_max(text_channel_list)
	channel_score = text_channel_list.mean(0)
	# channel_score = text_channel_list[0][image_i]

	plt.bar(torch.arange(len(channel_score)), channel_score,edgecolor='black', lw=0.5,alpha=0.8)
	plt.tight_layout()
	plt.savefig(f'visual/{dataset}/text_channel.pdf')
	plt.show()

	plt.figure(figsize=(8, 6))
	visual_channel_list = visual_channel_list[:, image_i]
	visual_channel_list = min_max(visual_channel_list)
	channel_score = visual_channel_list.mean(0)
	# channel_score = visual_channel_list[0][image_i]
	print(channel_score)
	plt.bar(torch.arange(len(channel_score)), channel_score,edgecolor='black', lw=0.5,alpha=0.8)
	plt.tight_layout()
	plt.savefig(f'visual/{dataset}/image_channel.pdf')
	plt.show()

	detensor_image(image[image_i])
	#
	# # for i in range(visual_spatial.shape[0]):
	# score = visual_spatial[0][image_i].detach()
	# index = torch.argsort(score,descending=True)
	# t = 0
	# for n,v in zip([50,49,49,49],[1,0.8,0.6,0.4]):
	# 	score[index[t:t+n]] = v
	# 	t = t+n
	# score = score[1:].reshape(14,14).detach().cpu().numpy()
	# # mask = mask[visual_spatial_list[i][image_i]]
	# # spatial = mask
	# score = cv2.resize(score, (224, 224),interpolation=cv2.INTER_NEAREST)
	# plt.imshow(score, cmap='gray')
	# plt.imsave(f'visual/{dataset}/image_mask.pdf',score,cmap='gray')
	# plt.show()


def min_max(x):
	res = torch.zeros_like(x)
	for i, v in enumerate(x):
		res[i] = (v - min(v))/(max(v) - min(v))
	return res



# You can also save it using PIL
# pil_img_to_save = Image.fromarray(rgb_image_numpy)
# pil_img_to_save.save("recovered_image.png")
if __name__ == '__main__':
	# img = Image.open('visual/samples/Laysan_Albatross_0092_834.jpg')
	# plt.imshow(img)
	# plt.show()
	# img = transform(img)
	dataset_list = [
		# 'caltech101',
		# 'oxford_pets',
		# 'stanford_cars',
		# 'oxford_flowers',
		# 'food101',
		# 'fgvc_aircraft',
		'sun397',
		# 'dtd',
		# 'eurosat',
		# 'ucf101',
		# 'imagenet',
	]

	image_list = [-4,]
	for dataset in dataset_list:
		plot_attention(dataset)


	#
	# main()