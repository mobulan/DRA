import argparse
import os
import sys
import time

import torch

from dassl.utils import setup_logger, set_random_seed, collect_env_info
from dassl.config import get_cfg_default
from dassl.engine import build_trainer
from yacs.config import CfgNode

from setting import _C
# custom

import datasets.oxford_pets
import datasets.oxford_flowers
import datasets.fgvc_aircraft
import datasets.dtd
import datasets.eurosat
import datasets.stanford_cars
import datasets.food101
import datasets.sun397
import datasets.caltech101
import datasets.ucf101
import datasets.imagenet
from yacs.config import CfgNode as CN

import datasets.imagenet_sketch
import datasets.imagenetv2
import datasets.imagenet_a
import datasets.imagenet_r

import trainers.ddra
import trainers.mmadapter
from parse_test_res import calculate_results, process_results_xd, process_results_b2n


def print_args(args, cfg):
    print("***************")
    print("** Arguments **")
    print("***************")
    optkeys = list(args.__dict__.keys())
    optkeys.sort()
    for key in optkeys:
        print("{}: {}".format(key, args.__dict__[key]))
    # print("************")
    # print("** Config **")
    # print("************")
    # print(cfg)


def reset_cfg(cfg, args):
    if args.root:
        cfg.DATASET.ROOT = args.root

    if args.output_dir:
        cfg.OUTPUT_DIR = args.output_dir

    if args.resume:
        cfg.RESUME = args.resume

    if args.seed:
        cfg.SEED = args.seed

    if args.source_domains:
        cfg.DATASET.SOURCE_DOMAINS = args.source_domains

    if args.target_domains:
        cfg.DATASET.TARGET_DOMAINS = args.target_domains

    if args.transforms:
        cfg.INPUT.TRANSFORMS = args.transforms

    if args.trainer:
        cfg.TRAINER.NAME = args.trainer

    if args.backbone:
        cfg.MODEL.BACKBONE.NAME = args.backbone

    if args.head:
        cfg.MODEL.HEAD.NAME = args.head


def extend_cfg(cfg):
    """
    Add new config variables.

    E.g.
        from yacs.config import CfgNode as CN
        cfg.TRAINER.MY_MODEL = CN()
        cfg.TRAINER.MY_MODEL.PARAM_A = 1.
        cfg.TRAINER.MY_MODEL.PARAM_B = 0.5
        cfg.TRAINER.MY_MODEL.PARAM_C = False
    """
    from yacs.config import CfgNode as CN
    cfg.CUPL_PATH = ''
    cfg.TRAINER.MMADAPTER = CN()
    cfg.TRAINER.MMADAPTER.TEXT_CTX_INIT = ""  # initialization words
    cfg.TRAINER.MMADAPTER.PREC = "amp"  # fp16, fp32, amp

    # Put text prompt ctx before transformer
    cfg.TRAINER.MMADAPTER.ADAPTER_START = 4
    cfg.TRAINER.MMADAPTER.q = 0.5
    cfg.TRAINER.MMADAPTER.ADAPTER_END = 12
    cfg.TRAINER.MMADAPTER.ADAPTER_DIM = 32
    cfg.TRAINER.MMADAPTER.ADAPTER_SCALE = 0.1
    cfg.DATASET.SUBSAMPLE_CLASSES = "all"  # all, base or new


def setup_cfg(args):
    cfg = get_cfg_default()
    extend_cfg(cfg)

    # 1. From the dataset config file
    if args.dataset_config_file:
        cfg.merge_from_file(args.dataset_config_file)

    # 2. From the method config file
    if args.config_file:
        cfg.merge_from_file(args.config_file)

    # 3. From input arguments
    reset_cfg(cfg, args)

    # 4. From optional input arguments
    cfg.merge_from_other_cfg(args.opts)
    cfg_path = os.path.join(args.cfg_path,'config.txt')
    with open(cfg_path, 'w') as f:
        print(cfg, file=f, flush=True)
    # if cfg.DATASET.NAME in ["ImageNet","SUN397"]:
    #     cfg.OPTIM.MAX_EPOCH=10
    #     cfg.DATALOADER.TRAIN_X.BATCH_SIZE=128
    cfg.freeze()

    return cfg


def single_dataset(args):
    cfg = setup_cfg(args)
    setup_logger(args.output_dir)
    if cfg.SEED >= 0:

        print("Setting fixed seed: {}".format(cfg.SEED))
        set_random_seed(cfg.SEED)


    if torch.cuda.is_available() and cfg.USE_CUDA:
        torch.backends.cudnn.benchmark = True

    # print_args(args, cfg)
    # print("Collecting env info ...")
    # print("** System info **\n{}\n".format(collect_env_info()))

    trainer = build_trainer(cfg)
    # print(f'Parameters {count_parameters(trainer.model):.3f} M')
    # torch.compile(trainer)

    if args.eval_only:
        trainer.load_model(args.model_dir, epoch=args.load_epoch)

        # t = time.time()
        trainer.test()
        # print(f"Inference time: {time.time()-t:.3f}")
        sys.stdout.close()
        return

    if not args.no_train:
        # t = time.time()
        trainer.train()
        # print(f"Training time: {time.time() - t:.3f}")
    sys.stdout.close()


def cross_domain(args, shot, dataset_list, seed_list):
    T1 = time.time()
    exp_dir = os.path.join('output', f'{args.trainer}', f'Cross_Domain', args.comment)
    args.cfg_path = exp_dir
    os.makedirs(exp_dir, exist_ok=True)
    source_dataset = 'imagenet'
    args.opts.OPTIM.MAX_EPOCH = 1
    args.CFG = 'vit_b16_ep5_imnet'
    for seed in seed_list:
        print('·=·-·=·-·=·-·=·-·=·-·=·-·=·-·=·-·=·-·=·-·=·-·=·-·=·-')
        print(f'== Source Dataset: {source_dataset} == *** == Seed: {seed} ==')
        args.seed = seed
        seed_dir = os.path.join(source_dataset, f'seed{seed}')
        args.config_file = f'configs/trainers/{args.trainer}/{args.CFG}.yaml'
        args.dataset_config_file = f'configs/datasets/{source_dataset}.yaml'
        args.opts.CUPL_PATH = os.path.join(args.opts.CUPL_PATH,f'CuPL_prompts_{source_dataset}.json')
        args.opts.DATASET.NUM_SHOTS = shot
        # Train Base
        args.output_dir = os.path.join(exp_dir, 'source', seed_dir)
        args.opts.DATASET.SUBSAMPLE_CLASSES = 'all'
        args.model_dir = args.output_dir
        args.eval_only = False
        args.no_train = False
        single_dataset(args)

        for dataset in dataset_list:
            print('·=·-·=·-·=·-·=·-·=·-·=·-·=·-·=·-·=·-·=·-·=·-·=·-·=·-')
            print(f'== Target Dataset: {dataset} == *** == Seed: {seed} ==')
            args.seed = seed
            seed_dir = os.path.join(dataset, f'seed{seed}')
            args.config_file = f'configs/trainers/{args.trainer}/{args.CFG}.yaml'
            args.dataset_config_file = f'configs/datasets/{dataset}.yaml'
            args.opts.CUPL_PATH = os.path.join('gpt3_prompts', f'CuPL_prompts_{dataset}.json')
            args.opts.DATASET.NUM_SHOTS = shot

            # Test New
            load_ep = args.opts.OPTIM.MAX_EPOCH
            args.opts.DATASET.SUBSAMPLE_CLASSES = 'all'
            args.output_dir = os.path.join(exp_dir, 'target', seed_dir)
            args.load_epoch = load_ep
            args.eval_only = True
            args.no_train = True
            single_dataset(args)
        print(f'Dataset {dataset} Time: {int((time.time() - T1) // 60):d} min '
              f'{int((time.time() - T1) % 60):d} s')

    calculate_results(os.path.join(exp_dir, 'source'))
    calculate_results(os.path.join(exp_dir, 'target'))
    process_results_xd(os.path.join(exp_dir, 'results.txt'))
    print(f'Total Datasets Time: {int((time.time() - T1) // 60):d} min '
          f'{int((time.time() - T1) % 60):d} s')

def few_shot(args, shots, dataset_list, seed_list):
    for shot in shots:
        T1 = time.time()
        exp_dir = os.path.join('output', f'{args.trainer}',f'Few_Shot_{shot}', args.comment)
        args.cfg_path = exp_dir
        os.makedirs(exp_dir, exist_ok=True)
        for dataset in dataset_list:
            # if dataset in ['imagenet', 'sun397',]:
            #     args.opts.OPTIM.MAX_EPOCH = 10
            # else:
            #     args.opts.OPTIM.MAX_EPOCH = 50
            for seed in seed_list:
                print('·=·-·=·-·=·-·=·-·=·-·=·-·=·-·=·-·=·-·=·-·=·-·=·-·=·-')
                print(f'== Dataset: {dataset} == *** == Seed: {seed} ==')
                args.seed = seed
                seed_dir = os.path.join(dataset, f'seed{seed}')
                args.config_file = f'configs/trainers/{args.trainer}/{args.CFG}.yaml'
                args.dataset_config_file = f'configs/datasets/{dataset}.yaml'
                args.opts.CUPL_PATH = os.path.join('gpt3_prompts', f'CuPL_prompts_{dataset}.json')
                args.opts.DATASET.NUM_SHOTS = shot
                args.opts.DATASET.SUBSAMPLE_CLASSES = 'base'
                # Train Base
                args.output_dir = os.path.join(exp_dir, 'train', seed_dir)
                args.eval_only = False
                args.no_train = False
                single_dataset(args)

        calculate_results(os.path.join(exp_dir, 'train'))
        print(f'Total Datasets Time: {int((time.time() - T1) // 60):d} min '
              f'{int((time.time() - T1) % 60):d} s')


def base_to_new(args, shots, dataset_list, seed_list):
    for shot in shots:
        T1 = time.time()
        exp_dir = os.path.join('output', f'{args.trainer}',f'Base_to_New_{shot}', args.comment)
        args.cfg_path = exp_dir
        os.makedirs(exp_dir, exist_ok=True)
        for dataset in dataset_list:
            # if dataset in ['imagenet', 'sun397',]:
            #     args.opts.OPTIM.MAX_EPOCH = 10
            # else:
            # args.opts.OPTIM.MAX_EPOCH = 5
            for seed in seed_list:
                print('·=·-·=·-·=·-·=·-·=·-·=·-·=·-·=·-·=·-·=·-·=·-·=·-·=·-')
                print(f'== Dataset: {dataset} == *** == Seed: {seed} ==')
                args.seed = seed
                seed_dir = os.path.join(dataset, f'seed{seed}')
                args.CFG = 'vit_b16_ep5_imnet' if 'imagenet' in dataset else 'vit_b16_ep5'
                # args.CFG = 'vit_b16_ep5'
                args.config_file = f'configs/trainers/{args.trainer}/{args.CFG}.yaml'
                args.dataset_config_file = f'configs/datasets/{dataset}.yaml'
                args.opts.CUPL_PATH = os.path.join('gpt3_prompts', f'CuPL_prompts_{dataset}.json')
                args.opts.DATASET.NUM_SHOTS = shot
                # Train Base
                args.output_dir = os.path.join(exp_dir, 'train_base', seed_dir)
                args.opts.DATASET.SUBSAMPLE_CLASSES = 'base'
                args.eval_only = False
                single_dataset(args)

                # Test New
                load_ep = args.opts.OPTIM.MAX_EPOCH
                model_dir = args.output_dir
                args.opts.DATASET.SUBSAMPLE_CLASSES = 'new'
                args.output_dir = os.path.join(exp_dir, 'test_new', seed_dir)
                args.model_dir = model_dir
                args.load_epoch = load_ep
                args.eval_only = True
                single_dataset(args)
            print(f'Dataset {dataset} Time: {int((time.time() - T1) // 60):d} min '
                  f'{int((time.time() - T1) % 60):d} s')

        calculate_results(os.path.join(exp_dir, 'train_base'))
        calculate_results(os.path.join(exp_dir, 'test_new'))
        process_results_b2n(os.path.join(exp_dir, 'results.txt'))
        print(f'Total Datasets Time: {int((time.time() - T1) // 60):d} min '
              f'{int((time.time() - T1) % 60):d} s')
def main(search_mode=None,seed=None):
    args = _C.clone()
    dataset_list = [
        # 'caltech101',
        # 'oxford_pets',
        'stanford_cars',
        # 'oxford_flowers',
        # 'food101',
        # 'fgvc_aircraft',
        # 'sun397',
        # 'dtd',
        # 'eurosat',
        # 'ucf101',
        # 'imagenet',
    ]

    cross_domain_list = [
        'imagenetv2',
        'imagenet_sketch',
        'imagenet_a',
        'imagenet_r',
    ]
    if search_mode is not None:
        for item in search_mode:
            args.merge_from_list(item)

    # seed_list = [1,2,3]
    # seed_list = [1]

    # seed_list = [4,5,6]
    # seed_list = [2,5,14]
    seed_list = [2]
    if seed is not None:
        seed_list = seed
    # shots = [16]
    # shots = [8,4,2,1]
    # args.trainer = 'MultiModalAdapter'
    args.trainer = 'DDRA'
    # args.trainer = 'MRA'
    # args.trainer = 'ResMMA'
    # args.comment = f'Speed Baseline'  + time.strftime(' %m-%d_%H-%M', time.localtime())
    # args.comment = f'Visualization'  + time.strftime(' %m-%d_%H-%M', time.localtime())
    args.comment = 'True'  + time.strftime(' %m-%d_%H-%M', time.localtime())
    # args.comment = 'Original' + time.strftime(' %m-%d_%H-%M', time.localtime())


    base_to_new(args, [16], dataset_list, seed_list)
    # few_shot(args, shots, dataset_list, seed_list)
    # cross_domain(args, 16, [*cross_domain_list, *dataset_list[:-1]], seed_list)

def set_nested_value(d, keys, value):
    for key in keys[:-1]:
        d = d.setdefault(key, CfgNode())
    d[keys[-1]] = value


def grid_search():
    # 定义搜索空间
    # search_space = [
    #     ['opts.OPTIM.MAX_EPOCH', epoch]
    #     for epoch in range(6, 11, 1)
    # ]

    search_space = [
        ['opts.TRAINER.MMADAPTER.q', float(epoch.item())]
        for epoch in torch.linspace(0.0,1.0,11)
    ]


    # search_space = [
    #     ['opts.TRAINER.MMADAPTER.ADAPTER_DIM', dim]
    #     for dim in range(20, 33, 4)
    # ]
    # search_space = [['TRAINER.MMADAPTER.ADAPTER_DIM', dim] for dim in range(8, 49, 4)]

    # search_space = [
    #     ['opts.TRAINER.MMADAPTER.ADAPTER_START', dim]
    #     for dim in range(12, 1, -1)
    # ]


    print(search_space)
    # 遍历搜索空间
    for params in search_space:
        # 调用main函数，传递搜索参数
        main(search_mode=[params])

def seed_search():
    seedlist = [[x] for x in range(0, 21)]
    for seed in seedlist:
        main(seed=seed)

if __name__ == "__main__":

    main()
    # grid_search()
    # seed_search()

