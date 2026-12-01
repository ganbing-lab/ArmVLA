"""采集界面和数据集查看器共用的配置。"""

import os

import yaml


CONFIG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'config.yaml')


def load_config(config_path=CONFIG_PATH):
    with open(config_path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


def resolve_dataset_dir(config, config_path=CONFIG_PATH):
    """将相对的数据目录解析到配置文件所在目录。"""
    config_dir = os.path.dirname(os.path.abspath(config_path))
    return os.path.abspath(os.path.join(config_dir, config['recording']['output_dir']))
