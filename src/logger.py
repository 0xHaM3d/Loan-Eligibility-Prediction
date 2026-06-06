# import sys
import os
from datetime import datetime


class Logger:
    """
    Writes everything that goes to stdout into a .txt log file as well.
    Drop-in replacement — just call logger.print() instead of print().

    Usage:
        from src.logger import Logger
        logger = Logger('outputs/run_log.txt')
        logger.print('hello')        # shows in terminal AND saves to file
        logger.section('Step 1')     # prints a nice separator header
        logger.close()               # call at the end to flush and close
    """

    def __init__(self, path: str):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.path = path
        self._file = open(path, 'w', encoding='utf-8')

        # write a header so the log is self-documenting
        timestamp = datetime.now().strftime('%Y-%m-%d  %H:%M:%S')
        self._write_raw('Loan Eligibility Prediction — Run Log')
        self._write_raw(f'Started : {timestamp}')
        self._write_raw('=' * 70 + '\n')


    def print(self, *args, **kwargs):
        """Same signature as built-in print()."""
        # print to terminal as usual
        builtins_print = __builtins__['print'] if isinstance(__builtins__, dict) else __builtins__.print
        builtins_print(*args, **kwargs)

        # mirror to file
        sep = kwargs.get('sep', ' ')
        end = kwargs.get('end', '\n')
        line = sep.join(str(a) for a in args) + end
        self._file.write(line)
        self._file.flush()

    def section(self, title: str):
        """Print a clearly visible section header."""
        line = f'\n{"=" * 70}\n  {title.upper()}\n{"=" * 70}'
        self.print(line)

    def _write_raw(self, text: str):
        self._file.write(text + '\n')
        self._file.flush()

    def close(self):
        timestamp = datetime.now().strftime('%Y-%m-%d  %H:%M:%S')
        self._write_raw(f'\n{"=" * 70}')
        self._write_raw(f'Finished : {timestamp}')
        self._file.close()
        print(f'\nLog saved -> {self.path}')
