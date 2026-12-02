"""Read-only host USB enumeration before starting camera/robot services."""
from pathlib import Path
import time

USB_SYSFS = Path('/sys/bus/usb/devices')
LABELS = {'cam0': '头部', 'cam1': '右腕', 'cam2': '左腕'}


def usb_camera_inventory(expected, *, sysfs_root=USB_SYSFS):
    """Match real Orbbec USB serials; network cameras still use their ROS identity gate."""
    required = {key: value['serial_number'] for key, value in expected.items()
                if not value.get('net_device_ip')}
    found = []
    unreadable = []
    if required:
        try:
            devices = sorted(Path(sysfs_root).iterdir())
        except OSError as error:
            raise RuntimeError(f'无法读取主机USB枚举目录 {sysfs_root}：{error}；相机检查未通过') from error
        for device in devices:
            try:
                vendor = (device/'idVendor').read_text().strip().lower()
            except OSError:
                continue  # Interface entries and devices disappearing during enumeration.
            if vendor != '2bc5':
                continue
            try:
                serial = (device/'serial').read_text().strip()
            except OSError as error:
                unreadable.append(dict(path=device.name, error=str(error)))
                continue
            entry = dict(path=device.name, serial_number=serial)
            for field in ('product', 'speed'):
                try:
                    entry[field] = (device/field).read_text().strip()
                except OSError:
                    pass
            found.append(entry)
    present = {key: [item for item in found if item['serial_number'] == serial]
               for key, serial in required.items()}
    return dict(ready=all(len(matches) == 1 for matches in present.values()),
                expected_serials=required, missing=[key for key, matches in present.items() if not matches],
                duplicated=[key for key, matches in present.items() if len(matches) > 1],
                detected=found, unreadable=unreadable)


def controller_failure_hint():
    """Read-only diagnosis for the known wrist controller; never auto-recover it."""
    from .recover_wrist_usb import DEVICE, VENDOR, inspect_controller
    try:
        report = inspect_controller()
    except (OSError, RuntimeError):
        return None
    if (report['identity']['vendor'] == VENDOR and report['identity']['device'] == DEVICE
            and report['kernel_fault']['active']):
        return (f'内核报告腕部USB控制器{report["controller"]}已失效（HC died），'
                '重新插线可能无法恢复；需要管理员单独恢复该控制器')
    return None


def require_usb_cameras(expected, *, timeout=5., sysfs_root=USB_SYSFS,
                        clock=time.monotonic, sleep=time.sleep):
    """Allow a bounded USB re-enumeration, never reset USB or open a camera SDK."""
    deadline = clock()+timeout
    while True:
        result = usb_camera_inventory(expected, sysfs_root=sysfs_root)
        if result['ready']:
            return result
        if clock() >= deadline:
            break
        sleep(min(.1, max(0., deadline-clock())))
    missing = [f'{key}（{LABELS.get(key, key)}，SN={result["expected_serials"][key]}）'
               for key in result['missing']]
    details = []
    if missing:
        details.append('主机USB未检测到配置中的相机：'+ '、'.join(missing))
    if result['duplicated']:
        details.append('USB中发现重复序列号：'+', '.join(result['duplicated']))
    if result['detected']:
        details.append('当前检测到的Orbbec USB序列号：'+', '.join(item['serial_number'] for item in result['detected']))
    if result['unreadable']:
        details.append('部分Orbbec USB设备序列号不可读：'+str(result['unreadable']))
    if Path(sysfs_root) == USB_SYSFS:
        from .recover_wrist_usb import SERIALS
        if result['expected_serials'] == SERIALS:
            hint = controller_failure_hint()
            if hint:
                details.insert(0, hint)
    raise RuntimeError('；'.join(details)+'；请检查相机供电、USB数据线及Hub，必要时直接连接主机USB 3接口。'
                       '任务执行未获相机授权，不会通过修改绑定或跳过身份检查继续。')
