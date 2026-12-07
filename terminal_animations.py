import sys
import time
import threading

def load_data_animation(event: threading.Event):
    while True:
        if event.is_set():
            break
        for dots in ["", ".", "..", "..."]:
            if event.is_set():
                break
            sys.stdout.write("\r\033[KPreprocessing Data" + dots)
            sys.stdout.flush()
            time.sleep(0.5)

    print("\r\033[KData Preprocessed")
