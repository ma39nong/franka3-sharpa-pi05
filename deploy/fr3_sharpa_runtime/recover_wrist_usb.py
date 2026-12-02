"""Explicit recovery of this workstation's failed, otherwise empty wrist USB controller.

Default is read-only. --recover needs administrator authentication. No ROS/SDK
processes, global USB resets, PCI bus resets or robot commands are used.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import time

TARGET = '0000:71:00.0'
VENDOR, DEVICE = '0x1b21', '0x2426'
SERIALS = {'cam1': 'CV2B96100048', 'cam2': 'CV2L761000F8'}
ROBOT_OWNERS = {
    'deploy.fr3_sharpa_runtime.run', 'deploy.fr3_sharpa_runtime.hardware_session',
    'deploy.fr3_sharpa_runtime.sdk_direct_motion_ros', 'deploy.fr3_sharpa_runtime.async_soft_motion_ros',
}


def fault_from_lines(lines):
    """An old HC-died entry is cleared by a later driver initialization."""
    relevant = [line for line in lines if 'xhci_hcd '+TARGET+':' in line]
    failed = initialized = -1
    for index, line in enumerate(relevant):
        if any(text in line for text in ('HC died', 'host controller not responding', 'assume dead')):
            failed = index
        if 'new USB bus registered' in line or 'xHCI Host Controller' in line:
            initialized = index
    return dict(active=failed > initialized, recent_log=relevant[-10:])


def controller_log():
    result = subprocess.run(['journalctl', '-k', '-b', '--no-pager', '-o', 'short-iso'],
                            capture_output=True, text=True, timeout=10, check=False)
    if result.returncode:
        raise RuntimeError('无法读取内核日志，不能确认控制器故障；未执行恢复')
    return fault_from_lines(result.stdout.splitlines())


def inspect_controller(*, sysfs=Path('/sys'), proc=Path('/proc'), fault=None):
    target = Path(sysfs)/'bus/pci/devices'/TARGET
    identity = {name: (target/name).read_text().strip() for name in ('vendor', 'device', 'class')}
    driver = (target/'driver').resolve().name if (target/'driver').exists() else None
    buses = [p.name for p in target.glob('usb*') if p.is_dir()]
    children = []
    for entry in (Path(sysfs)/'bus/usb/devices').iterdir():
        if entry.name.startswith('usb') or not (entry/'idVendor').exists():
            continue
        try:
            entry.resolve().relative_to(target.resolve())
        except ValueError:
            continue
        row = {'path': entry.name}
        for name in ('idVendor', 'idProduct', 'serial', 'product'):
            try:row[name] = (entry/name).read_text().strip()
            except OSError:pass
        children.append(row)
    owners = []
    for process in Path(proc).glob('[0-9]*'):
        try:
            words = (process/'cmdline').read_bytes().decode(errors='replace').split('\0')
            if ROBOT_OWNERS.intersection(words):
                owners.append(dict(pid=int(process.name), command=' '.join(words)[:500]))
        except OSError:pass
    return dict(controller=TARGET, identity=identity, driver=driver, usb_buses=buses,
                usb_children=children, robot_owners=owners,
                kernel_fault=controller_log() if fault is None else fault)


def validate_recovery(report):
    if report['controller'] != TARGET or report['identity'] != dict(vendor=VENDOR, device=DEVICE, **{'class': '0x0c0330'}):
        raise RuntimeError('PCI身份与已核对的相机控制器不符；拒绝恢复')
    if report['driver'] != 'xhci_hcd':
        raise RuntimeError('控制器驱动与预期不符；拒绝恢复')
    if report['usb_children']:
        raise RuntimeError('控制器下仍有USB设备，拒绝在设备使用期间重新绑定：'+str(report['usb_children']))
    if report['robot_owners']:
        raise RuntimeError('仍存在机器人执行进程，先正常停止：'+str(report['robot_owners']))
    if not report['kernel_fault']['active']:
        raise RuntimeError('没有核对到当前HC-died故障；不复位正常控制器')


def recover():
    before = inspect_controller()
    validate_recovery(before)
    if os.geteuid() != 0:
        raise PermissionError('恢复USB控制器需要管理员身份验证；请在本机使用sudo或系统认证窗口，不要发送密码')
    driver = Path('/sys/bus/pci/drivers/xhci_hcd')
    target = Path('/sys/bus/pci/devices')/TARGET
    # Revalidate immediately before the only privileged mutation.
    validate_recovery(inspect_controller())
    unbound = False
    try:
        (driver/'unbind').write_text(TARGET+'\n')
        unbound = True
        time.sleep(1.)
        (driver/'bind').write_text(TARGET+'\n')
    finally:
        # Best effort restoration if bind fails; never leave a deliberately
        # unbound controller merely because the first reattach raised an error.
        if unbound and not (target/'driver').exists():
            (driver/'bind').write_text(TARGET+'\n')
    deadline = time.monotonic()+15
    while True:
        after = inspect_controller()
        detected = {row.get('serial', '') for row in after['usb_children']}
        ready = all(serial in detected for serial in SERIALS.values()) and not after['kernel_fault']['active']
        if ready or time.monotonic() >= deadline:
            return dict(status='PASS' if ready else 'NOT_READY', before=before, after=after,
                        required_serials=SERIALS, robot_commands_sent=0)
        time.sleep(.25)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--recover', action='store_true', help='仅重新绑定已核对且无USB设备的故障相机控制器，需要管理员认证')
    args = parser.parse_args()
    try:
        report = recover() if args.recover else dict(status='READ_ONLY', **inspect_controller())
    except (OSError, RuntimeError) as error:
        print(json.dumps(dict(status='FAIL', error=str(error)), ensure_ascii=False), flush=True)
        raise SystemExit(1) from None
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    if args.recover and report['status'] != 'PASS':
        raise SystemExit(1)


if __name__ == '__main__':
    main()
