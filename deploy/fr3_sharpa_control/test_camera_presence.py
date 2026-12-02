"""Camera startup physical-presence checks, using fake sysfs only."""
from types import SimpleNamespace

import pytest

from deploy.fr3_sharpa_runtime import camera_presence, camera_probe, camera_startup


@pytest.fixture
def expected():
    return {
        'cam0': dict(serial_number='HEAD-NET', net_device_ip='192.168.1.123', semantic='cam_high'),
        'cam1': dict(serial_number='CV2B96100048', net_device_ip='', semantic='cam_right_wrist'),
        'cam2': dict(serial_number='CV2L761000F8', net_device_ip='', semantic='cam_left_wrist'),
    }


def device(root, name, serial, *, vendor='2bc5', speed='5000'):
    folder = root/name
    folder.mkdir()
    (folder/'idVendor').write_text(vendor)
    (folder/'serial').write_text(serial)
    (folder/'product').write_text('Synthetic USB camera')
    (folder/'speed').write_text(speed)
    return folder


def test_both_expected_wrist_cameras_match_without_opening_them(tmp_path, expected):
    device(tmp_path, '1-2', expected['cam1']['serial_number'])
    device(tmp_path, '2-3', expected['cam2']['serial_number'])
    # A different device or an interface entry must not count as a second camera.
    device(tmp_path, '1-4', 'mouse', vendor='046d')
    (tmp_path/'1-2:1.0').mkdir()
    result = camera_presence.require_usb_cameras(expected, sysfs_root=tmp_path, timeout=0)
    assert result['ready'] and not result['missing']
    assert set(result['expected_serials']) == {'cam1', 'cam2'}
    assert len(result['detected']) == 2


@pytest.mark.parametrize('missing', [('cam1',), ('cam2',), ('cam1', 'cam2')])
def test_missing_device_error_names_exact_side_and_serial(tmp_path, expected, missing):
    for key in ('cam1', 'cam2'):
        if key not in missing:
            device(tmp_path, key, expected[key]['serial_number'])
    with pytest.raises(RuntimeError, match='主机USB未检测到') as error:
        camera_presence.require_usb_cameras(expected, sysfs_root=tmp_path, timeout=0)
    for key in missing:
        assert expected[key]['serial_number'] in str(error.value)
        assert ('右腕' if key == 'cam1' else '左腕') in str(error.value)
    assert 'Hub' in str(error.value)


def test_an_unbound_camera_does_not_substitute_for_a_missing_wrist(tmp_path, expected):
    device(tmp_path, '1-2', 'DIFFERENT-SERIAL')
    with pytest.raises(RuntimeError, match='DIFFERENT-SERIAL'):
        camera_presence.require_usb_cameras(expected, sysfs_root=tmp_path, timeout=0)


def test_duplicate_serial_does_not_pass_identity_precheck(tmp_path, expected):
    for name in ('1-2', '1-3'):
        device(tmp_path, name, expected['cam1']['serial_number'])
    device(tmp_path, '2-2', expected['cam2']['serial_number'])
    with pytest.raises(RuntimeError, match='重复序列号：cam1'):
        camera_presence.require_usb_cameras(expected, sysfs_root=tmp_path, timeout=0)


def test_unreadable_usb_identity_is_reported_instead_of_assumed(tmp_path, expected):
    folder = device(tmp_path, '1-2', expected['cam1']['serial_number'])
    (folder/'serial').unlink()
    with pytest.raises(RuntimeError, match='序列号不可读'):
        camera_presence.require_usb_cameras(expected, sysfs_root=tmp_path, timeout=0)


def test_unavailable_sysfs_has_explicit_error(tmp_path, expected):
    with pytest.raises(RuntimeError, match='无法读取主机USB枚举目录'):
        camera_presence.require_usb_cameras(expected, sysfs_root=tmp_path/'missing', timeout=0)


def test_network_only_contract_does_not_require_usb_inventory(tmp_path, expected):
    result = camera_presence.require_usb_cameras({'cam0': expected['cam0']}, sysfs_root=tmp_path/'missing')
    assert result['ready'] and result['expected_serials'] == {}


def test_transient_reenumeration_can_complete_within_bounded_wait(tmp_path, expected):
    clock = [0.]
    sleeps = []
    def sleep(seconds):
        clock[0] += seconds
        sleeps.append(seconds)
        if len(sleeps) == 2:
            device(tmp_path, '1-2', expected['cam1']['serial_number'])
            device(tmp_path, '1-3', expected['cam2']['serial_number'])
    result = camera_presence.require_usb_cameras(expected, sysfs_root=tmp_path, timeout=.5,
                                                clock=lambda: clock[0], sleep=sleep)
    assert result['ready'] and clock[0] == pytest.approx(.2)


def test_wait_has_a_finite_deadline(tmp_path, expected):
    clock = [0.]
    def sleep(seconds): clock[0] += seconds
    with pytest.raises(RuntimeError, match='USB未检测到'):
        camera_presence.require_usb_cameras(expected, sysfs_root=tmp_path, timeout=.25,
                                            clock=lambda: clock[0], sleep=sleep)
    assert clock[0] == pytest.approx(.25)


def test_missing_usb_prevents_container_takeover_and_parallel_home_start(tmp_path, monkeypatch, expected):
    startup = object.__new__(camera_startup.CameraStartup)
    startup.config = tmp_path/'cameras.yaml'
    startup.expected = expected
    startup.hardware = SimpleNamespace(compose=['docker', 'compose'])
    calls = []
    startup.command = lambda args, **kwargs: calls.append(args) or ''
    startup.inspect = lambda: pytest.fail('Missing USB must fail before inspecting/stopping services')
    def absent(contract):
        return camera_presence.require_usb_cameras(contract, sysfs_root=tmp_path, timeout=0)
    monkeypatch.setattr(camera_startup, 'require_usb_cameras', absent)
    with pytest.raises(RuntimeError, match='主机USB未检测到'):
        startup.up(exclusive=True, defer_camera_check=True)
    assert len(calls) == 1 and calls[0][-1] == '--check'
    assert not any('up' in command or 'stop' in command for command in calls)


def test_standalone_probe_fails_on_missing_usb_before_creating_ros_node(tmp_path, monkeypatch, expected):
    monkeypatch.setattr(camera_probe, 'camera_contract', lambda _: expected)
    def absent(contract):
        return camera_presence.require_usb_cameras(contract, sysfs_root=tmp_path, timeout=0)
    monkeypatch.setattr(camera_probe, 'require_usb_cameras', absent)
    # Native ROS / Orbbec imports must not be needed to diagnose physical absence.
    with pytest.raises(RuntimeError, match='CV2B96100048'):
        camera_probe.probe(tmp_path/'cameras.yaml')


def test_existing_ros_identity_check_still_rejects_wrong_serial(expected):
    serials = {key: entry['serial_number'] for key, entry in expected.items()}
    camera_probe.check_serials(expected, serials)
    serials['cam1'] = 'WRONG-CAMERA'
    with pytest.raises(ValueError, match='实际序列号.*不符'):
        camera_probe.check_serials(expected, serials)


@pytest.mark.parametrize('deferred', [False, True])
def test_present_usb_preserves_existing_startup_and_parallel_home_policy(tmp_path, monkeypatch, expected, deferred):
    for key in ('cam1', 'cam2'):
        device(tmp_path, key, expected[key]['serial_number'])
    startup = object.__new__(camera_startup.CameraStartup)
    startup.config = tmp_path/'cameras.yaml'
    startup.expected = expected
    startup.stopped = []
    startup.started = None
    startup.hardware = SimpleNamespace(compose=['docker', 'compose'], is_openpi=lambda *args: True)
    calls = []
    startup.command = lambda args, **kwargs: calls.append(args) or ''
    startup.inspect = lambda: []
    startup.release = lambda: None
    startup.probe = lambda: dict(status='PASS', serials={key: entry['serial_number'] for key, entry in expected.items()})
    startup.containers = lambda: [dict(Id='test-container', Config=dict(Labels={'com.docker.compose.service': 'openpi-cameras'}))]
    monkeypatch.setattr(camera_startup, 'require_usb_cameras', lambda contract:
        camera_presence.require_usb_cameras(contract, sysfs_root=tmp_path, timeout=0))
    result = startup.up(exclusive=True, defer_camera_check=deferred)
    assert result['status'] == 'PASS' and result['usb_inventory']['ready']
    assert result['readiness']['status'] == ('PENDING' if deferred else 'PASS')
    assert calls[-1][-3:] == ['-d', 'franka-control', 'teleop-control']



def test_known_dead_controller_is_explained_before_cable_suggestions(tmp_path, monkeypatch, expected):
    monkeypatch.setattr(camera_presence, 'USB_SYSFS', tmp_path)
    hint = '内核报告腕部USB控制器0000:71:00.0已失效（HC died）'
    monkeypatch.setattr(camera_presence, 'controller_failure_hint', lambda: hint)
    with pytest.raises(RuntimeError) as error:
        camera_presence.require_usb_cameras(expected, sysfs_root=tmp_path, timeout=0)
    assert str(error.value).startswith(hint)


def test_controller_diagnosis_does_not_interfere_when_cameras_are_present(tmp_path, monkeypatch, expected):
    for key in ('cam1', 'cam2'):
        device(tmp_path, key, expected[key]['serial_number'])
    monkeypatch.setattr(camera_presence, 'USB_SYSFS', tmp_path)
    monkeypatch.setattr(camera_presence, 'controller_failure_hint', lambda: pytest.fail('Healthy camera presence needs no recovery hint'))
    assert camera_presence.require_usb_cameras(expected, sysfs_root=tmp_path, timeout=0)['ready']
