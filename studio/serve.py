"""Opens the studio in the browser: python studio/serve.py"""
import functools
import http.server
import os
import webbrowser

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class Handler(http.server.SimpleHTTPRequestHandler):
    extensions_map = {**http.server.SimpleHTTPRequestHandler.extensions_map, ".js": "text/javascript", ".people": "application/octet-stream"}

    def end_headers(self):
        self.send_header("Cache-Control", "no-cache")
        super().end_headers()

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0 if os.environ.get("ANY_PORT") else 8010), functools.partial(Handler, directory=ROOT))
    address = "http://127.0.0.1:%d/studio/index.html" % server.server_address[1]
    print("Estúdio aberto em", address, "- Ctrl+C fecha.", flush=True)
    webbrowser.open(address)
    server.serve_forever()
