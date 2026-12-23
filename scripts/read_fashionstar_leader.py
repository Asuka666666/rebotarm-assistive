#!/usr/bin/python3
"""Read Fashion Star leader angles in servo ID order. No calibration or motor control."""
import argparse
import csv
import sys
import time
from contextlib import ExitStack
from pathlib import Path

import serial
from serial.tools.list_ports import comports

PORT = Path('/dev/serial/by-id/usb-1a86_USB_Serial-if00-port0')
IDS = range(7)


def query(bus, servo, *, ping=False):
    # Fashion Star UART SDK: ping (1) or single-turn position query (10).
    code, size = (1, 1) if ping else (10, 3)
    request = bytes([0x12, 0x4c, code, 1, servo])
    bus.write(request + bytes([sum(request) & 255]))
    response = bus.read(size + 5)
    if (len(response) != size + 5 or
            response[:5] != bytes([5, 0x1c, code, size, servo]) or
            sum(response[:-1]) & 255 != response[-1]):
        raise ValueError(f'ID {servo}: invalid reply {response.hex() or "(timeout)"}')
    if not ping:
        return int.from_bytes(response[5:7], 'little', signed=True) / 10


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--frames', type=int, default=100, help='0 for continuous')
    parser.add_argument('--hz', type=int, default=30)
    parser.add_argument('--csv', type=Path, help='create a new raw measurement log')
    args = parser.parse_args()
    if args.frames < 0 or not 1 <= args.hz <= 60:
        parser.error('use frames >= 0 and 1 <= hz <= 60')
    matches = [p.device for p in comports() if (p.vid, p.pid) == (0x1a86, 0x7523)]
    if matches != [str(PORT.resolve(strict=True))]:
        sys.exit('Expected exactly one CH340 leader adapter')
    with ExitStack() as stack:
        bus = stack.enter_context(serial.Serial(str(PORT), 1000000, timeout=.025,
                                               write_timeout=.1, exclusive=True))
        for i in IDS:
            query(bus, i, ping=True)
        print('Ping OK: IDs 0..6. Single-turn degrees, uncalibrated.')
        if args.csv:
            log = csv.writer(stack.enter_context(args.csv.open('x', newline='')))
            log.writerow(['start_monotonic_ns', 'end_monotonic_ns', *[f'id{i}_deg' for i in IDS]])
        count = failed = 0
        start = last_print = time.monotonic()
        try:
            while not args.frames or count < args.frames:
                t = time.monotonic_ns()
                try:
                    angles = [query(bus, i) for i in IDS]
                except ValueError as error:
                    print(error, file=sys.stderr)
                    failed += 1
                    bus.reset_input_buffer()
                    if failed >= 3:
                        sys.exit('Stopped after three invalid frames')
                else:
                    end = time.monotonic_ns()
                    if args.csv:
                        log.writerow([t, end, *angles])
                    if count == 0 or time.monotonic() - last_print >= .2:
                        print(' '.join(f'ID{i}={a:6.1f}' for i, a in enumerate(angles)), flush=True)
                        last_print = time.monotonic()
                count += 1
                time.sleep(max(0, 1 / args.hz - (time.monotonic_ns() - t) / 1e9))
        except KeyboardInterrupt:
            pass
        elapsed = time.monotonic() - start
        print(f'{count-failed}/{count} valid scans, {(count-failed)/elapsed:.2f} Hz')


if __name__ == '__main__':
    main()
