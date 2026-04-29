import time


def main() -> None:
    print("Worker started. No queued jobs configured yet.")
    while True:
        time.sleep(30)


if __name__ == "__main__":
    main()
