import copy
import json
import math
from collections import OrderedDict
import os.path as osp
import torch
import torch.nn as nn
from einops import rearrange
from torch.nn import functional as F
from torch.cuda.amp import GradScaler, autocast

from dassl.engine import TRAINER_REGISTRY, TrainerX
from dassl.utils import load_pretrained_weights, load_checkpoint
from dassl.optim import build_optimizer, build_lr_scheduler

from clip import clip
# from clip.model import build_model
from clip.ddmodel import build_model



def _get_clones(module, N):
	return nn.ModuleList([copy.deepcopy(module) for i in range(N)])


def load_clip_to_cpu(cfg):
	backbone_name = cfg.MODEL.BACKBONE.NAME
	url = clip._MODELS[backbone_name]
	model_path = clip._download(url)
	try:
		model = torch.jit.load(model_path, map_location="cpu").eval()
		state_dict = None
	except RuntimeError:
		state_dict = torch.load(model_path, map_location="cpu")
	model = build_model(state_dict or model.state_dict())
	return model


def format_reverse(x):
	conv_in = False if len(x.shape) == 3 else True
	if conv_in:
		res = rearrange(x, 'b c h w -> b (h w) c').contiguous()
	else:
		h = int(math.sqrt(x.shape[-2]))
		res = rearrange(x, 'b (h w) c -> b c h w', h=h).contiguous()
	return res


class TextEncoder(nn.Module):
	def __init__(self, clip_model):
		super().__init__()
		self.transformer = clip_model.transformer
		self.positional_embedding = clip_model.positional_embedding
		self.ln_final = clip_model.ln_final
		self.text_projection = clip_model.text_projection
		self.dtype = clip_model.dtype

	def forward(self, prompts, tokenized_prompts, retrun_adapater_func=None):
		x = prompts + self.positional_embedding.type(self.dtype)
		x = x.permute(1, 0, 2)  # NLD -> LND
		self.transformer.tokenize = tokenized_prompts
		if retrun_adapater_func == None:
			x = self.transformer(x)
		else:
			x = self.transformer([x, retrun_adapater_func, tokenized_prompts])
		x = x.permute(1, 0, 2)  # LND -> NLD
		x = self.ln_final(x).type(self.dtype)

		# x.shape = [batch_size, n_ctx, transformer.width]
		# take features from the eot embedding (eot_token is the highest number in each sequence)
		x = x[torch.arange(x.shape[0]), tokenized_prompts.argmax(dim=-1)] @ self.text_projection
		return x


def spatial_attention(x, linear=None):
	N, B, C = x.shape
	if linear is not None:
		x = linear[0](x)
	map = torch.einsum('mbj,nbj->bmn', x, x)
	map = map * C ** -0.5
	map = F.softmax(map, dim=-1).mean(-2)
	# score = map
	score = F.gumbel_softmax(map, hard=False, dim=-1).squeeze()
	return score


def channel_attention(x, linear=None):
	N, B, C = x.shape
	if linear is not None:
		x = linear[0](x)

	x_center = x - x.mean(0, keepdim=True)
	map = torch.einsum('nbj,nbk->bjk', x_center, x_center)/(N-1)
	id = torch.arange(map.shape[-1], device=x.device)
	map = map[:,id,id]

	# map = torch.einsum('nbj,nbk->bjk', x, x)
	# map = map * N ** -0.5
	# map = F.softmax(map, dim=-1).mean(-2)

	# score = F.gumbel_softmax(map, hard=False, dim=-1).squeeze()
	score = map
	return score


def sort_value(x, score):
	B, N = score.shape
	index = torch.argsort(score, dim=-1, descending=True)
	dim_value = torch.arange(B).unsqueeze(0).expand(N, B)
	sort_value = x[index.permute(1, 0), dim_value]
	return sort_value, index


def reverse_sort(x, index):
	# print(f'MAP Shape{map.shape}')
	inv_index = index.argsort(dim=1)
	B, N = index.shape
	dim_value = torch.arange(B).unsqueeze(0).expand(N, B)
	sort_value = x[inv_index.permute(1, 0), dim_value]
	return sort_value


class VisualAdapter(nn.Module):
	def __init__(self, d_model, mid_dim, s=0.1, p=0.4):
		super().__init__()

		self.adapter_list = nn.ModuleList()

		# Traditional Adapter
		self.down = nn.Sequential(nn.Linear(d_model, mid_dim), nn.ReLU())
		self.up = nn.Linear(mid_dim, d_model)
		self.adapter = nn.Sequential(nn.Linear(mid_dim, mid_dim), nn.ReLU())

		self.sp_linear = nn.ModuleList([nn.Linear(mid_dim, mid_dim)])
		self.ch_linear = nn.ModuleList([nn.Linear(mid_dim, mid_dim)])


		self.s = s
		self.mid_dim = mid_dim
		self.dropout = nn.Dropout(p)
		self.mid_dim = mid_dim

		self.loss = 0


	def forward(self, x, shared_adapter=None, map=None):
		x = self.down(x)

		res = x

		if self.training:
			spatial_score = spatial_attention(x, self.sp_linear)
			channel_score = channel_attention(x, self.ch_linear)
			x, spatial_index = sort_value(x, spatial_score)
			channel_index = torch.argsort(channel_score)
			mask = self.mask_generator(x, channel_index)
			x = x * mask


			x = reverse_sort(x, spatial_index)

		x = self.adapter(x)
		x = self.up(x)

		if self.training:
			with torch.no_grad():
				res = self.up(self.adapter(res.detach())).detach()
			self.loss = F.l1_loss(x,res)

		x = x * self.s
		return x

	@torch.no_grad()
	def mask_generator(self, x, channel_index):
		N, B, C = x.shape

		# n_list = [99, 99]
		# n_list = [66, 66, 66]
		n_list = [50, 49, 49, 49]
		# n_list = [40, 40, 39, 39, 39]


		# p_list = [1.0, 0.5]
		# p_list = [1.0, 0.25]
		# p_list = [1.0, 0.7, 0.4]
		# p_list = [1.0, 0.6, 0.2]
		p_list = [1.0, 0.8, 0.6, 0.4]
		# p_list = [1.0, 0.7, 0.4, 0.1]
		# p_list = [1.0, 0.8, 0.6, 0.4, 0.2]




		t = 0
		mask = []

		for n, p in zip(n_list, p_list):
			n = x[t:t + n].shape[0]
			reserve_dim = int(self.mid_dim * p)
			top_indices = channel_index[:, :reserve_dim]

			sub_mask = torch.zeros(n, B, self.mid_dim, device=x.device, dtype=x.dtype)
			top_indices = top_indices.unsqueeze(0).expand(n, B, -1)
			sub_mask.scatter_(-1, top_indices, 1.0)
			if reserve_dim > 0 and p > 0:  # 避免除以零或对空张量操作
				sub_mask /= p
			mask.append(sub_mask)
			t += n
		mask = torch.cat(mask, dim=0)
		return mask


class TextAdapter(nn.Module):
	def __init__(self, d_model, mid_dim, s=0.1, p=0.4):
		super().__init__()

		self.down = nn.Sequential(nn.Linear(d_model, mid_dim), nn.ReLU())
		self.adapter = nn.Sequential(nn.Linear(mid_dim, mid_dim), nn.ReLU())
		self.up = nn.Linear(mid_dim, d_model)

		self.sp_linear = nn.ModuleList([nn.Linear(mid_dim, mid_dim)])
		self.ch_linear = nn.ModuleList([nn.Linear(mid_dim, mid_dim)])
		self.s = s
		self.dropout = nn.Dropout(p)
		self.mid_dim = mid_dim
		self.loss = 0

	def forward(self, x, shared_adapter=None, map=None):
		x = self.down(x)
		res = x

		if self.training:

			spatial_score = spatial_attention(x, self.sp_linear)
			channel_score = channel_attention(x, self.ch_linear)

			x, spatial_index = sort_value(x, spatial_score)
			channel_index = torch.argsort(channel_score)

			mask = self.mask_generator(x, channel_index)
			x = x * mask

			x = reverse_sort(x, spatial_index)

		x = self.adapter(x)
		x = self.up(x)


		if self.training:
			with torch.no_grad():
				res = self.up(self.adapter(res.detach())).detach()
			self.loss = F.l1_loss(x,res)

		x = x * self.s
		return x

	@torch.no_grad()
	def mask_generator(self, x, channel_index):
		N, B, C = x.shape
		# n_list = [39, 39]
		# n_list = [26, 26, 26]
		n_list = [20, 20, 20, 20]
		# n_list = [16, 16, 16, 16, 16]

		# p_list = [1.0, 0.5]
		# p_list = [1.0, 0.25]
		# p_list = [1.0, 0.7, 0.4]
		# p_list = [1.0, 0.6, 0.2]
		p_list = [1.0, 0.8, 0.6, 0.4]
		# p_list = [1.0, 0.7, 0.4, 0.1]
		# p_list = [1.0, 0.8, 0.6, 0.4, 0.2]
		t = 0
		mask = []

		for n, p in zip(n_list, p_list):
			n = x[t:t + n].shape[0]
			reserve_dim = int(self.mid_dim * p)
			top_indices = channel_index[:, :reserve_dim]
			# print(top_indices.shape)

			sub_mask = torch.zeros(n, B, self.mid_dim, device=x.device, dtype=x.dtype)
			top_indices = top_indices.unsqueeze(0).expand(n, B, -1)
			sub_mask.scatter_(-1, top_indices, 1.0)
			if reserve_dim > 0 and p > 0:  # 避免除以零或对空张量操作
				sub_mask /= p
			mask.append(sub_mask)
			t += n
		mask = torch.cat(mask, dim=0)
		return mask


class AdapterLearner(nn.Module):
	def __init__(self, cfg, classnames, clip_model):
		super().__init__()

		self.n_cls = len(classnames)
		clip_imsize = clip_model.visual.input_resolution
		cfg_imsize = cfg.INPUT.SIZE[0]
		assert cfg_imsize == clip_imsize, f"cfg_imsize ({cfg_imsize}) must equal to clip_imsize ({clip_imsize})"

		# print(f'Num Layers {num_layers}')
		self.layers = list(range(cfg.TRAINER.MMADAPTER.ADAPTER_START - 1, cfg.TRAINER.MMADAPTER.ADAPTER_END))
		print(self.layers)
		self._build_text_embedding(cfg, classnames, clip_model)

		self.adapter_scale = float(cfg.TRAINER.MMADAPTER.ADAPTER_SCALE)


		self.text_adapter = [None] * len(self.layers)
		self.visual_adapter = [None] * len(self.layers)

		self.text_adapter = self.build_adapter(TextAdapter, self.layers,
		                                       clip_model.ln_final.weight.shape[0],
		                                       cfg.TRAINER.MMADAPTER.ADAPTER_DIM,
		                                       self.adapter_scale
		                                       )

		self.visual_adapter = self.build_adapter(VisualAdapter, self.layers,
		                                         clip_model.visual.ln_post.weight.shape[0],
		                                         cfg.TRAINER.MMADAPTER.ADAPTER_DIM,
		                                         self.adapter_scale)

		self.text_adapter2 = [None] * len(self.layers)
		self.visual_adapter2 = [None] * len(self.layers)

		# self.text_adapter2 = self.build_adapter(TextAdapter, self.layers,
		#                                        clip_model.ln_final.weight.shape[0],
		#                                        cfg.TRAINER.MMADAPTER.ADAPTER_DIM,
		#                                        self.adapter_scale
		#                                        )
		#
		# self.visual_adapter2 = self.build_adapter(VisualAdapter, self.layers,
		#                                          clip_model.visual.ln_post.weight.shape[0],
		#                                          cfg.TRAINER.MMADAPTER.ADAPTER_DIM,
		#                                          self.adapter_scale)

		self.shared_adapter = [None]*12
		self.shared_adapter = self.build_adapter(nn.Linear, self.layers,
		                                         cfg.TRAINER.MMADAPTER.ADAPTER_DIM,
		                                         cfg.TRAINER.MMADAPTER.ADAPTER_DIM)
		self.shared_adapter.requires_grad_(False)
		self.apply(self.init_weights)

	def build_adapter(self, classname, layers, *args):
		module_list = nn.ModuleList()
		for i in range(len(layers)):
			module_list.append(classname(*args))
		return module_list

	def init_weights(self, m):
		if isinstance(m, (nn.Linear)):
			nn.init.kaiming_normal_(m.weight, mode="fan_out",nonlinearity='relu')
			if m.bias is not None:
				nn.init.constant_(m.bias, 0)

	def return_text_adapter(self, index):
		if index in self.layers:
			index = self.layers.index(index)
			return self.text_adapter[index], self.text_adapter2[index], self.shared_adapter[index], self.adapter_scale
		else:
			return None, None, None, None

	def return_visual_adapter(self, index):
		if index in self.layers:
			index = self.layers.index(index)
			return self.visual_adapter[index], self.visual_adapter2[index], self.shared_adapter[
				index], self.adapter_scale
		else:
			return None, None, None, None

	def _build_text_embedding(self, cfg, classnames, clip_model):
		dtype = clip_model.dtype
		text_ctx_init = cfg.TRAINER.MMADAPTER.TEXT_CTX_INIT
		#

		classnames = [name.replace("_", " ") for name in classnames]
		prompts = [text_ctx_init + " " + name + "." for name in classnames]
		self.prompts = prompts
		tokenized_prompts = torch.cat([clip.tokenize(p) for p in prompts])
		with torch.no_grad():
			embedding = clip_model.token_embedding(tokenized_prompts).type(dtype)

		# self.token_embedding = nn.Parameter(embedding)
		with torch.no_grad():
			self.text_feature = clip_model.encode_text(tokenized_prompts)
		self.register_buffer("token_embedding", embedding)
		self.register_buffer("tokenized_prompts", tokenized_prompts)


	def forward(self):
		embedding = self.token_embedding
		# embedding = self.get_token_embedding()
		return embedding, self.return_text_adapter, self.return_visual_adapter


class CustomCLIP(nn.Module):
	def __init__(self, cfg, classnames, clip_model):
		super().__init__()

		self.adapter_learner = AdapterLearner(cfg, classnames, clip_model)
		self.tokenized_prompts = self.adapter_learner.tokenized_prompts
		self.image_encoder = clip_model.visual
		self.text_encoder = TextEncoder(clip_model)
		self.logit_scale = clip_model.logit_scale
		self.dtype = clip_model.dtype
		self.text_features_for_inference = None
		self.cos = nn.CosineSimilarity(dim=-1, eps=1e-8)

		# XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX
		# self.x_feature = None
		# self.label = None
		# XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX

	def encode_text(self, prompts, tokenized_prompts, text_adapter_func=None):
		if text_adapter_func is not None:
			text_features = self.text_encoder(
				prompts, tokenized_prompts, text_adapter_func
			)
		else:
			text_features = self.text_encoder(
				prompts, tokenized_prompts
			)
		return text_features

	def encode_image(self, image, visual_adapter_func=None):
		if visual_adapter_func is not None:
			image_features = self.image_encoder(
				[image.type(self.dtype), visual_adapter_func]
			)
		else:
			image_features = self.image_encoder(
				image.type(self.dtype)
			)
		return image_features

	def forward(self, image, label=None):

		token_embedding, text_adapter, visual_adapter = self.adapter_learner()
		tokenized_prompts = self.tokenized_prompts

		if self.adapter_learner.training:
			text_features = self.encode_text(
				token_embedding, tokenized_prompts, text_adapter
			)
		else:
			if self.text_features_for_inference is None:
				self.text_features_for_inference = self.encode_text(
					token_embedding, tokenized_prompts, text_adapter
				)
			text_features = self.text_features_for_inference

		image_features = self.encode_image(image, visual_adapter)

		text_features = F.normalize(text_features, dim=-1)
		image_features = F.normalize(image_features, dim=-1)

		logit_scale = self.logit_scale.exp()
		logits = logit_scale * image_features @ text_features.t()

		if self.training and label is not None:
			loss_dist = 0
			for i in range(len(self.adapter_learner.layers)):
				loss_dist += self.adapter_learner.text_adapter[i].loss
				loss_dist += self.adapter_learner.visual_adapter[i].loss
			# loss_dist /= len(self.adapter_learner.layers)
			# loss_dist *= 0.1
			# print(loss_dist)
			return logits, loss_dist
		else:
			return logits


@TRAINER_REGISTRY.register()
class DDRA(TrainerX):

	def check_cfg(self, cfg):
		assert cfg.TRAINER.MMADAPTER.PREC in ["fp16", "fp32", "amp"]

	def build_model(self):
		cfg = self.cfg
		classnames = self.dm.dataset.classnames

		print(f"Loading CLIP (backbone: {cfg.MODEL.BACKBONE.NAME})")
		clip_model = load_clip_to_cpu(cfg)

		if cfg.TRAINER.MMADAPTER.PREC == "fp32" or cfg.TRAINER.MMADAPTER.PREC == "amp":
			# CLIP's default precision is fp16
			clip_model.float()

		print("Building custom CLIP")
		self.model = CustomCLIP(cfg, classnames, clip_model)

		print("Turning off gradients in both the image and the text encoder")

		for name, param in self.model.named_parameters():
			if "text_adapter" not in name and "visual_adapter" not in name and "shared_adapter" not in name:
				param.requires_grad_(False)

		# Double check
		num_trainable_params = 0
		enabled = set()
		for name, param in self.model.named_parameters():
			if param.requires_grad:
				enabled.add(name)
				num_trainable_params += param.data.nelement()
		# print(f"Parameters to be updated: {enabled}")
		print(f"Number of trainable parameters: {num_trainable_params}")

		if cfg.MODEL.INIT_WEIGHTS:
			load_pretrained_weights(self.model.adapter_learner, cfg.MODEL.INIT_WEIGHTS)

		self.model.to(self.device)
		# NOTE: only give prompt_learner to the optimizer
		self.optim = build_optimizer(self.model.adapter_learner, cfg.OPTIM)
		self.sched = build_lr_scheduler(self.optim, cfg.OPTIM)
		self.register_model("adapter_learner", self.model.adapter_learner, self.optim, self.sched)

		self.scaler = torch.amp.GradScaler('cuda') if cfg.TRAINER.MMADAPTER.PREC == "amp" else None


	def forward_backward(self, batch):
		image, label = self.parse_batch_train(batch)
		prec = self.cfg.TRAINER.MMADAPTER.PREC
		if prec == "amp":
			with torch.amp.autocast('cuda'):
				output, loss_m = self.model(image, label)
				loss = F.cross_entropy(output, label)
				if loss_m is not None:
					loss += loss_m
			self.optim.zero_grad()
			self.scaler.scale(loss).backward()
			self.scaler.step(self.optim)
			self.scaler.update()
		else:
			output, loss_m = self.model(image)
			loss = F.cross_entropy(output, label)
			self.model_backward_and_update(loss)

		loss_summary = {
			"loss": loss.detach().item()
		}

		if (self.batch_idx + 1) == self.num_batches:
			self.update_lr()

		return loss_summary

	def parse_batch_train(self, batch):
		input = batch["img"]
		label = batch["label"]
		input = input.to(self.device)
		label = label.to(self.device)
		return input, label

	def load_model(self, directory, epoch=None):

		if not directory:
			print("Note that load_model() is skipped as no pretrained model is given")
			return

		names = self.get_model_names()

		# By default, the best model is loaded
		model_file = "model-best.pth.tar"

		if epoch is not None:
			model_file = "model.pth.tar-" + str(epoch)

		for name in names:
			model_path = osp.join(directory, name, model_file)

			if not osp.exists(model_path):
				raise FileNotFoundError('Model not found at "{}"'.format(model_path))

			checkpoint = load_checkpoint(model_path)
			state_dict = checkpoint["state_dict"]
			epoch = checkpoint["epoch"]

			# Ignore fixed token vectors
			if "token_embedding" in state_dict:
				del state_dict["token_embedding"]
			if "tokenized_prompts" in state_dict:
				del state_dict["tokenized_prompts"]

			# # Ignore fixed token vectors
			# if "token_prefix" in state_dict:
			# 	del state_dict["token_prefix"]
			#
			# if "token_suffix" in state_dict:
			# 	del state_dict["token_suffix"]

			print("Loading weights to {} " 'from "{}" (epoch = {})'.format(name, model_path, epoch))
			# set strict=False
			self._models[name].load_state_dict(state_dict, strict=False)
