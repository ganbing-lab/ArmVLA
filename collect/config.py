"""采集界面和数据集查看器共用的配置。"""

import os

import yaml


CONFIG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'config.yaml')


class _ConfigLoader(yaml.SafeLoader):
    """Fail on duplicate YAML keys instead of silently losing a configured view."""

    def construct_mapping(self, node, deep=False):
        keys = set()
        for key, _ in node.value:
            if key.tag == 'tag:yaml.org,2002:merge':
                continue
            name = self.construct_object(key, deep=deep)
            if name in keys:
                raise ValueError(f'配置第 {key.start_mark.line + 1} 行重复键: {name}')
            keys.add(name)
        return super().construct_mapping(node, deep=deep)


def load_config(config_path=CONFIG_PATH):
    with open(config_path, 'r', encoding='utf-8') as f:
        return yaml.load(f, Loader=_ConfigLoader)


def resolve_dataset_dir(config, config_path=CONFIG_PATH):
    """将相对的数据目录解析到配置文件所在目录。"""
    config_dir = os.path.dirname(os.path.abspath(config_path))
    return os.path.abspath(os.path.join(config_dir, config['recording']['output_dir']))
