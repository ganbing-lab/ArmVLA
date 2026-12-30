"""Validate the two physical arms before opening the serial port."""

import math


def _ids(values, name):
    if (not isinstance(values, list) or len(values) != 7
            or any(type(i) is not int or not 0 <= i < 254 for i in values)
            or len(set(values)) != 7):
        raise ValueError(f'{name} 需要七个不同的整数 ID（0–253）')
    return set(values)


def servo_id(value):
    if type(value) is int or (isinstance(value, str) and value.isascii() and value.isdecimal()
                              and str(int(value)) == value):
        if 0 <= int(value) < 254:
            return int(value)
    raise ValueError(f'舵机 ID 无效: {value!r}')


def _positive(value):
    return type(value) in (int, float) and math.isfinite(value) and value > 0


def validate_arms(config, calibration):
    executor = _ids(config['executor_servos']['ids'], '执行臂')
    controller = _ids(config['controller_servos']['ids'], '操控臂')
    if executor & controller:
        raise ValueError('操控臂与执行臂 ID 不得重叠')
    for sid in executor | controller:
        try:
            calibration.encoder_limits(sid)
        except KeyError as exc:
            raise ValueError(f'缺少舵机 {sid} 标定') from exc

    recording = config.get('recording', {})
    if not _positive(recording.get('mirror_hz')):
        raise ValueError('mirror_hz 必须是正有限数')
    if type(recording.get('read_executor_feedback', True)) is not bool:
        raise ValueError('read_executor_feedback 必须是布尔值')

    raw = config['controller_servos']['mirror_map']
    mapping = {servo_id(k): servo_id(v) for k, v in raw.items()}
    knob = config.get('gripper_control')
    if knob is not None:
        source = servo_id(knob['controller_servo_id'])
        target = servo_id(knob['executor_servo_id'])
        if source not in controller or target not in executor:
            raise ValueError('夹爪与旋钮 ID 必须分别属于执行臂和操控臂')
        controller.remove(source)
        executor.remove(target)
        for key, minimum in (('encoder_period', 2), ('controller_counts_per_turn', 1),
                             ('max_close_lead_enc', 1)):
            value = knob.get(key, minimum)
            if type(value) is not int or value < minimum:
                raise ValueError(f'{key} 需要不小于 {minimum} 的整数')
        if type(knob.get('increasing_opens', True)) is not bool:
            raise ValueError('increasing_opens 必须是布尔值')
    if len(raw) != len(mapping) or set(mapping) != controller or set(mapping.values()) != executor:
        raise ValueError('mirror_map 必须一一对应且不得重复映射夹爪旋钮')

    clamp = {}
    for key, limits in config.get('mirror_clamp', {}).items():
        sid = servo_id(key)
        lo, hi = limits['min'], limits['max']
        if type(lo) not in (float, int) or type(hi) not in (float, int):
            raise ValueError(f'舵机 {sid} 钳位需要数值')
        if sid not in controller or sid in clamp or not math.isfinite(lo) or not math.isfinite(hi) or lo > hi:
            raise ValueError(f'舵机 {sid} 钳位配置无效')
        clamp[sid] = (lo, hi)
    return mapping, clamp
