import logging
import os
import threading
import atexit
import uuid
from io import BytesIO

class MinioLogHandler(logging.Handler):
    """
    Thread-safe logging handler that writes logs to a buffer, local file, and periodically uploads to MinIO.
    """
    def __init__(self, s3_client, bucket_name, log_key, local_folder=None, upload_interval=10):
        super().__init__()
        self.s3_client = s3_client
        self.bucket_name = bucket_name
        self.log_key = f"{log_key.rsplit('.',1)[0]}-{uuid.uuid4()}.log"
        self.log_buffer = BytesIO()
        self.formatter = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")
        self.setFormatter(self.formatter)
        self.upload_interval = upload_interval
        self.lock = threading.Lock()
        self.should_stop = threading.Event()
        self._upload_thread = None

        # local file setup
        if local_folder:
            os.makedirs(local_folder, exist_ok=True)
            self.local_file_path = os.path.join(local_folder, os.path.basename(self.log_key))
            self.local_file = open(self.local_file_path, "a", buffering=1)  # line-buffered
        else:
            self.local_file = None

    def start_uploader_thread(self):
        if self._upload_thread is None:
            self._upload_thread = threading.Thread(target=self._periodic_uploader, daemon=True)
            self._upload_thread.start()
            atexit.register(self.close)

    def _periodic_uploader(self):
        while not self.should_stop.wait(self.upload_interval):
            self.flush()
        self.flush()  # final flush on stop

    def emit(self, record):
        try:
            msg = self.format(record)
            with self.lock:
                # write to buffer (bytes)
                self.log_buffer.write((msg + "\n").encode("utf-8"))
                # write to local file
                if self.local_file:
                    self.local_file.write(msg + "\n")
                # immediate console
                print(msg, flush=True)
        except Exception as e:
            print(f"Logging emit failed: {e}", flush=True)

    def flush(self):
        with self.lock:
            if self.log_buffer.tell() > 0:
                self.log_buffer.seek(0)
                log_content = self.log_buffer.getvalue()
                try:
                    self.s3_client.put_object(
                        Bucket=self.bucket_name,
                        Key=self.log_key,
                        Body=log_content
                    )
                    self.log_buffer.seek(0)
                    self.log_buffer.truncate(0)
                    print(f"Uploaded log chunk to MinIO at '{self.log_key}'", flush=True)
                except Exception as e:
                    print(f"Failed to upload log chunk to MinIO: {e}", flush=True)

    def close(self):
        self.should_stop.set()
        if self._upload_thread and self._upload_thread.is_alive():
            self._upload_thread.join()
        if self.local_file:
            self.local_file.close()
        super().close()
        self.log_buffer.close()