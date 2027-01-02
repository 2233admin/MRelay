# SPDX-License-Identifier: GPL-3.0-only
# Additional terms: see NOTICE
"""Python runs this by itself when its folder is on PYTHONPATH: whoever imports bpy first takes a seat.

A seat is a lock on a file, which the system gives back when the process ends, however it ends. So there is
nothing to remember, nothing to clean up, and no more Blenders at once than seats. Without MRELAY_SEATS it
does nothing."""

import os
import sys
import time


class Seat:
    held = None

    def find_spec(self, name, path=None, target=None):
        if name == "bpy" and Seat.held is None:
            self.take(os.environ["MRELAY_SEATS"], int(os.environ.get("MRELAY_SEAT_COUNT", "2")))
        return None  # the usual finders go on from here

    def take(self, folder, count, patience=600):
        os.makedirs(folder, exist_ok=True)
        until, told = time.time() + patience, False
        while True:
            for n in range(count):
                file = open(os.path.join(folder, f"{n}.seat"), "a+")  # noqa: SIM115 - stays open as long as we run
                try:
                    lock(file)
                except OSError:
                    file.close()
                    continue
                Seat.held = file
                return
            if time.time() > until:
                raise RuntimeError(f"等了 {patience} 秒，{count} 个 Blender 都没空出来")
            if not told:
                told = True
                print(f"@ 已经有 {count} 个 Blender 在跑，排队等", file=sys.stderr, flush=True)
            time.sleep(0.5)


def lock(file):
    if os.name == "nt":
        import msvcrt

        file.seek(0)
        msvcrt.locking(file.fileno(), msvcrt.LK_NBLCK, 1)
    else:
        import fcntl

        fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)


if os.environ.get("MRELAY_SEATS"):
    sys.meta_path.insert(0, Seat())
