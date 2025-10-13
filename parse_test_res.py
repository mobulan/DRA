"""
Goal
---
1. Read test results from log.txt files
2. Compute mean and std across different folders (seeds)

Usage
---
Assume the output files are saved under output/my_experiment,
which contains results of different seeds, e.g.,

my_experiment/
    seed1/
        log.txt
    seed2/
        log.txt
    seed3/
        log.txt

Run the following command from the root directory:

$ python tools/parse_test_res.py output/my_experiment

Add --ci95 to the argument if you wanna get 95% confidence
interval instead of standard deviation:

$ python tools/parse_test_res.py output/my_experiment --ci95

If my_experiment/ has the following structure,

my_experiment/
    exp-1/
        seed1/
            log.txt
            ...
        seed2/
            log.txt
            ...
        seed3/
            log.txt
            ...
    exp-2/
        ...
    exp-3/
        ...

Run

$ python tools/parse_test_res.py output/my_experiment --multi-exp
"""
import os.path
import re
import numpy as np
import os.path as osp
import argparse
from collections import OrderedDict, defaultdict
from yacs.config import CfgNode as CN
from dassl.utils import check_isfile, listdir_nohidden


def compute_ci95(res):
	return 1.96 * np.std(res) / np.sqrt(len(res))


def parse_function(*metrics, directory="", args=None, end_signal=None):
	# print(f"Parsing files in {directory}")
	subdirs = listdir_nohidden(directory, sort=True)

	outputs = []
	# print(metrics)
	for subdir in subdirs:
		fpath = osp.join(directory, subdir, "log.txt")
		assert check_isfile(fpath)
		good_to_go = False
		output = OrderedDict()

		with open(fpath, "r") as f:
			lines = f.readlines()

			for line in lines:
				line = line.strip()

				if line == end_signal:
					# print('done')
					good_to_go = True

				for metric in metrics:
					match = metric["regex"].search(line)
					if match and good_to_go:
						if "file" not in output:
							output["file"] = fpath
						num = float(match.group(1))
						name = metric["name"]
						output[name] = num
						# print(output)

		if output:
			outputs.append(output)

	assert len(outputs) > 0, f"Nothing found in {directory}"

	metrics_results = defaultdict(list)

	for output in outputs:
		msg = ""
		for key, value in output.items():
			if isinstance(value, float):
				msg += f"{key}: {value:.2f}%. "
			else:
				msg += f"{key}: {value}. "
			if key != "file":
				metrics_results[key].append(value)
		print(msg)

	output_results = OrderedDict()

	# print("===")
	# print(f"Summary of directory: {directory}")
	for key, values in metrics_results.items():
		avg = np.mean(values)
		std = compute_ci95(values) if args.ci95 else np.std(values)
		print(f"* {key}: {avg:.2f}% +- {std:.2f}%")
		output_results[key] = avg
	# print("===")

	return output_results


def eval(args, end_signal):
	metric = {
		"name": args.keyword,
		"regex": re.compile(fr"\* {args.keyword}: ([\.\deE+-]+)%"),
	}
	# print(args.directory)
	log = Log(args.directory)
	mode = args.directory.split("/")[-1]
	log.info(mode)
	if args.multi_exp:
		final_results = defaultdict(list)
		for dataset in listdir_nohidden(args.directory, sort=True):
			directory = osp.join(args.directory, dataset)
			results = parse_function(
				metric, directory=directory, args=args, end_signal=end_signal
			)

			for key, value in results.items():
				final_results[key].append(value)
				log.info(f'{dataset:20}\t{value:.3f}', )
	# print("Average performance")
	# for key, values in final_results.items():
	# 	avg = np.mean(values)
	# 	print(f"* {key}: {avg:.2f}%")


	else:
		parse_function(
			metric, directory=args.directory, args=args, end_signal=end_signal
		)


class Log:
	def __init__(self, fname=None, write=True):
		super(Log, self).__init__()
		self.write = write
		start_with_bar = True if fname[0] == '/' else False
		self.fname = os.path.join(*(fname.split('/')[:-1]), 'results.txt')
		self.fname = '/' + self.fname if start_with_bar else self.fname
		# print(self.fname)
		# Create the file
		if self.write:
			with open(self.fname, 'a+') as f:
				pass

	def info(self, *info, end='\n'):
		print(*info, flush=True, end=end)
		if self.write:
			with open(self.fname, 'a+') as f:
				print(*info, file=f, flush=True, end=end)


def calculate_results(directory):
	args = CN()
	args.directory = directory
	args.ci95 = True
	args.multi_exp = True
	args.test_log = False
	args.keyword = 'accuracy'
	end_signal = "Evaluate on the *test* set"
	eval(args, end_signal)

	pass


import re

def calculate_harmonic_mean(a, b):
	"""计算调和平均数"""

	if a + b == 0:
		return 0
	return 2 * a * b / (a + b)


def process_results_b2n(file_path):
	"""
	处理结果文件，重新编排并计算调和平均数和总体平均值。

	Args:
		file_path (str): 结果文件的路径。

	Returns:
		str: 格式化后的结果字符串。
	"""

	# 读取并解析文件数据
	train_data = {}
	test_data = {}
	current_section = None

	with open(file_path, 'r') as f:
		for line in f:
			line = line.strip()
			if not line:
				continue
			if line == 'train_base':
				current_section = 'train_base'
				continue
			elif line == 'test_new':
				current_section = 'test_new'
				continue

			# 使用正则表达式解析数据集和数值
			match = re.match(r'^(\S+)\s+(\d+\.\d+)$', line)
			if match:
				dataset = match.group(1)
				value = float(match.group(2))
				if current_section == 'train_base':
					train_data[dataset] = value
				elif current_section == 'test_new':
					test_data[dataset] = value

	# 获取有序数据集列表并验证一致性
	datasets = list(train_data.keys())
	if datasets != list(test_data.keys()):
		raise ValueError("Dataset mismatch between train_base and test_new")

	# 计算调和平均数和收集数据
	hmean_values = []
	table_data = []
	for dataset in datasets:
		train_val = train_data[dataset]
		test_val = test_data[dataset]
		hmean = 2 * train_val * test_val / (train_val + test_val)
		hmean_values.append(hmean)
		table_data.append((dataset, train_val, test_val, hmean))

	# 计算平均值
	avg_train = sum(train_data.values()) / len(datasets)
	avg_test = sum(test_data.values()) / len(datasets)
	avg_hmean = 2 * avg_train * avg_test / (avg_train + avg_test)

	# 确定列宽
	max_name_len = max(len(dataset) for dataset in datasets + ['All Mean'])
	num_col_width = 10  # 数值列宽度（包含小数点后三位）

	# 生成表格
	header = f"{'Dataset':<{max_name_len}}  {'Train Base':>{num_col_width}}  {'Test New':>{num_col_width}}  {'H Mean':>{num_col_width}}"
	rows = []
	for data in table_data:
		rows.append(
			f"{data[0]:<{max_name_len}}  {data[1]:>{num_col_width}.3f}  {data[2]:>{num_col_width}.3f}  {data[3]:>{num_col_width}.3f}")

	# 添加空白行
	rows.append(f"")
	# 添加平均值行
	rows.append(
		f"{'All Mean':<{max_name_len}}  {avg_train:>{num_col_width}.3f}  {avg_test:>{num_col_width}.3f}  {avg_hmean:>{num_col_width}.3f}")

	with open(file_path, 'w') as f:
		print(header)
		print(header, file=f, flush=True)
		for row in rows:
			print(row)
			print(row,file=f, flush=True)


def process_results_xd(file_path):
	# 读取并解析文件数据
	source_data = {}
	target_data = {}
	current_section = None

	with open(file_path, 'r') as f:
		for line in f:
			line = line.strip()
			if not line:
				continue
			if line == 'source':
				current_section = 'source'
			elif line == 'target':
				current_section = 'target'
			else:
				# 使用更灵活的正则表达式解析
				match = re.match(r'^(\S+)\s+([\d.]+)$', line)
				if match:
					dataset = match.group(1)
					value = float(match.group(2))
					if current_section == 'source':
						source_data[dataset] = value
					elif current_section == 'target':
						target_data[dataset] = value

	# 分类数据集
	cross_entries = []
	dg_entries = []

	# 处理Cross Datasets（包含source的imagenet）
	if 'imagenet' in source_data:
		cross_entries.append(('imagenet', source_data['imagenet']))

	# 处理Domain Generalization（包含source的imagenet）
	dg_entries.append(('imagenet', source_data.get('imagenet', 0.0)))

	# 处理target数据集
	for dataset, acc in target_data.items():
		if dataset.startswith('imagenet'):
			dg_entries.append((dataset, acc))
		else:
			cross_entries.append((dataset, acc))

	# 计算平均值
	cross_acc_values = [acc for ds, acc in cross_entries if ds != 'imagenet']
	cross_avg = sum(cross_acc_values) / len(cross_acc_values) if cross_acc_values else 0

	dg_acc_values = [acc for ds, acc in dg_entries if ds != 'imagenet']
	dg_avg = sum(dg_acc_values) / len(dg_acc_values) if dg_acc_values else 0

	# 计算列宽（考虑平均值标签）
	avg_xd_label = "Average XD"
	avg_dg_label = "Average DG"

	cross_ds_list = [len(ds) for ds, _ in cross_entries] if cross_entries else []
	cross_ds_width = max(cross_ds_list + [len(avg_xd_label)]) if cross_ds_list else len(avg_xd_label)

	dg_ds_list = [len(ds) for ds, _ in dg_entries] if dg_entries else []
	dg_ds_width = max(dg_ds_list + [len(avg_dg_label)]) if dg_ds_list else len(avg_dg_label)

	num_width = 10  # 数值列宽度

	# 生成表头
	header = f"{'Dataset (XD)':<{cross_ds_width}}  {'Acc (XD)':>{num_width}}  " \
	         f"{'Dataset (DG)':<{dg_ds_width}}  {'Acc (DG)':>{num_width}}"

	# 生成表格行
	max_rows = max(len(cross_entries), len(dg_entries))
	rows = []
	for i in range(max_rows):
		cross_ds, cross_acc = cross_entries[i] if i < len(cross_entries) else ('', None)
		dg_ds, dg_acc = dg_entries[i] if i < len(dg_entries) else ('', None)

		cross_acc_str = f"{cross_acc:.3f}" if cross_acc is not None else ''
		dg_acc_str = f"{dg_acc:.3f}" if dg_acc is not None else ''

		row = f"{cross_ds:<{cross_ds_width}}  {cross_acc_str:>{num_width}}  " \
		      f"{dg_ds:<{dg_ds_width}}  {dg_acc_str:>{num_width}}"
		rows.append(row)

	# 生成平均值行
	avg_row = (
		f"{avg_xd_label:<{cross_ds_width}}  {cross_avg:>{num_width}.3f}  "
		f"{avg_dg_label:<{dg_ds_width}}  {dg_avg:>{num_width}.3f}"
	)

	# 打印结果
	with open(file_path, 'w') as f:
		print(header)
		print(header, file=f, flush=True)
		for row in rows:
			print(row)
			print(row,file=f, flush=True)
		print()
		print(file=f, flush=True)
		print(avg_row)
		print(avg_row, file=f, flush=True)



if __name__ == '__main__':
	# calculate_results(os.path.join('/data/mobulan/MMA/output/DDRA/Cross_Domain/Baseline + Pre Dropout 03-17_18-00', 'source'))
	# calculate_results(os.path.join('/data/mobulan/MMA/output/DDRA/Cross_Domain/Baseline + Pre Dropout 03-17_18-00', 'target'))
	calculate_results(os.path.join('/data/mobulan/MMA/output/DDRA/Base_to_New_16/M1 Union L1 DRA Cov 04-05_03-41', 'train_base'))
	calculate_results(os.path.join('/data/mobulan/MMA/output/DDRA/Base_to_New_16/M1 Union L1 DRA Cov 04-05_03-41', 'test_new'))

	# process_results_xd(os.path.join('/data/mobulan/MMA/output/DDRA/Cross_Domain/Baseline + Pre Dropout 03-17_18-00', 'results.txt' ))
	process_results_b2n("/data/mobulan/MMA/output/DDRA/Base_to_New_16/M1 Union L1 DRA Cov 04-05_03-41/results.txt")


#
# if __name__ == "__main__":
# 	parser = argparse.ArgumentParser()
# 	parser.add_argument("directory", type=str, help="path to directory")
# 	parser.add_argument(
# 		"--ci95", action="store_true", help=r"compute 95\% confidence interval"
# 	)
# 	parser.add_argument("--test-log", action="store_true", help="parse test-only logs")
# 	parser.add_argument(
# 		"--multi-exp", action="store_true", help="parse multiple experiments"
# 	)
# 	parser.add_argument(
# 		"--keyword", default="accuracy", type=str, help="which keyword to extract"
# 	)
# 	args = parser.parse_args()
#
# 	end_signal = "Evaluate on the *test* set"
# 	if args.test_log:
# 		end_signal = "=> result"
#
# 	main(args, end_signal)
