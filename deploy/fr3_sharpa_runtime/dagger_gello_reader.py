"""Run the dual GELLO serial readers in the existing teleop Python env."""
import json
import os
from pathlib import Path
import signal
import sys
import threading
import time
import uuid

import numpy as np


def main():
    def interrupt(_number,_frame):
        raise KeyboardInterrupt('GELLO input shutdown')
    signal.signal(signal.SIGTERM,interrupt)
    protocol=sys.stdout
    sys.stdout=sys.stderr  # Vendor diagnostics must never corrupt the JSON pipe.
    repo=Path(os.environ['SHARPA_GELLO_REPO'])
    for path in ('adapters/pico/src','portable_deps/gello_software',
                 'portable_deps/gello_software/third_party/DynamixelSDK/python/src'):
        sys.path.insert(0,str(repo/path))
    from pico_bimanual_franka_teleop.gello_input import _SideReader, DynamixelJointReader, load_gello_config
    config=load_gello_config(repo/'config/modes/gello.yaml')
    capture_inputs(config,protocol,reader_type=_SideReader,reader_factory=DynamixelJointReader,
                   stopped=threading.Event())


def capture_inputs(config,protocol,*,reader_type,reader_factory,stopped):
    """Independent input-only readers; opening one serial port cannot block the other."""
    output_lock=threading.Lock()
    def read_side(side):
        selected=getattr(config,side)
        while not stopped.is_set():
            reader=None
            try:
                reader=reader_type(side,selected,baudrate=config.baudrate,joint_ids=config.joint_ids,
                    signs=np.asarray(config.standard_signs)*np.asarray(selected.direction_correction),
                    max_joint_jump=config.max_joint_jump,stale_timeout=config.stale_timeout,
                    reader_factory=reader_factory)
                session=f'dagger-gello-{side}-'+uuid.uuid4().hex
                previous=None
                sequence=0
                while not stopped.is_set():
                    values,stamp,error,_=reader.snapshot()
                    if values is not None and not error and stamp!=previous and 0<=time.monotonic()-stamp<=config.stale_timeout:
                        previous=stamp
                        packet=dict(side=side,session=session,sequence=sequence,source_monotonic_s=stamp,
                                    positions=values.tolist())
                        with output_lock:
                            print(json.dumps(packet,allow_nan=False),file=protocol,flush=True)
                        sequence+=1
                    stopped.wait(.01)
            except Exception as error:
                print(f'{side} GELLO unavailable: {error}',file=sys.stderr,flush=True)
            finally:
                if reader is not None:
                    reader.close()
            stopped.wait(1.)
    threads=[threading.Thread(target=read_side,args=(side,),daemon=True,name=f'dagger-{side}-gello')
             for side in ('left','right')]
    try:
        for thread in threads:
            thread.start()
        while not stopped.wait(.1):
            if any(not thread.is_alive() for thread in threads):
                raise RuntimeError('GELLO input thread exited')
    finally:
        stopped.set()
        for thread in threads:
            thread.join(timeout=3)


if __name__=='__main__':
    main()
