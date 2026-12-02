"""Validate the recovery guards without root, sysfs writes, ROS or devices."""
from copy import deepcopy

import pytest

from deploy.fr3_sharpa_runtime.recover_wrist_usb import TARGET, fault_from_lines, validate_recovery


def report():
    return dict(controller=TARGET, identity=dict(vendor='0x1b21', device='0x2426', **{'class': '0x0c0330'}),
                driver='xhci_hcd', usb_children=[], robot_owners=[], kernel_fault=dict(active=True))


def test_actual_hc_died_sequence_is_detected():
    lines = [
        f'12:00 xhci_hcd {TARGET}: new USB bus registered, assigned bus number 4',
        f'13:21 xhci_hcd {TARGET}: AMD-Vi: Event logged [IO_PAGE_FAULT]',
        f'13:21 xhci_hcd {TARGET}: xHCI host controller not responding, assume dead',
        f'13:21 xhci_hcd {TARGET}: HC died; cleaning up',
    ]
    assert fault_from_lines(lines)['active']
    lines.append(f'14:00 xhci_hcd {TARGET}: new USB bus registered, assigned bus number 4')
    assert not fault_from_lines(lines)['active']


def test_other_controllers_faults_do_not_authorize_recovery():
    assert not fault_from_lines(['xhci_hcd 0000:09:00.0: HC died; cleaning up'])['active']


def test_only_the_empty_verified_failed_camera_controller_is_eligible():
    validate_recovery(report())


@pytest.mark.parametrize('key,value', [
    ('controller', '0000:09:00.0'), ('driver', 'other-driver'),
    ('usb_children', [dict(path='4-1', serial='CV2L761000F8')]),
    ('robot_owners', [dict(pid=123, command='active motion owner')]),
    ('kernel_fault', dict(active=False)),
])
def test_guards_reject_unsafe_or_unnecessary_recovery(key, value):
    data = report();data[key] = value
    with pytest.raises(RuntimeError):validate_recovery(data)


@pytest.mark.parametrize('key,value', [('vendor','0x1022'),('device','0x9999'),('class','0x010601')])
def test_exact_pci_identity_is_required(key, value):
    data = deepcopy(report());data['identity'][key] = value
    with pytest.raises(RuntimeError):validate_recovery(data)
