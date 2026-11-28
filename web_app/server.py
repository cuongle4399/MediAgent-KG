# -*- coding: utf-8 -*-
"""
MediAgent-KG Web Application Server with Real Clinical AI Backend
Author: Le Quoc Cuong (MSSV: 4651050031) - TS. Le Quang Hung
Department of Information Technology - Quy Nhon University
"""

import http.server
import socketserver
import webbrowser
import os
import sys
import socket
import json

# Import the Clinical Intelligence Engine
try:
    import clinical_brain
except ImportError:
    from web_app import clinical_brain

DEFAULT_PORT = 8080
DIRECTORY = os.path.dirname(os.path.abspath(__file__))

class MediAgentHandler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=DIRECTORY, **kwargs)

    def log_message(self, format, *args):
        sys.stderr.write(f"[MediAgent-Server] {format%args}\n")

    def do_POST(self):
        """Handle real-time medical reasoning API calls."""
        if self.path == "/api/chat":
            content_length = int(self.headers.get("Content-Length", 0))
            post_data = self.rfile.read(content_length).decode("utf-8")
            
            try:
                data = json.loads(post_data)
                user_message = data.get("message", "")
                chat_history = data.get("history", [])
                
                # Execute real clinical reasoning through the engine with conversation history
                ai_response = clinical_brain.process_query(user_message, history=chat_history)
                
                response_json = json.dumps(ai_response, ensure_ascii=False).encode("utf-8")
                
                self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(response_json)))
                self.send_header("Access-Control-Allow-Origin", "*")
                self.end_headers()
                self.wfile.write(response_json)
            except Exception as e:
                err_resp = json.dumps({"error": str(e)}, ensure_ascii=False).encode("utf-8")
                self.send_response(500)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(err_resp)))
                self.end_headers()
                self.wfile.write(err_resp)
        elif self.path == "/api/reset":
            try:
                clinical_brain.engine.session_topic = None
                self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Access-Control-Allow-Origin", "*")
                self.end_headers()
                self.wfile.write(b'{"status":"ok","message":"Session reset"}')
            except Exception as e:
                self.send_response(500)
                self.end_headers()
        else:
            self.send_response(404)
            self.end_headers()

    def do_OPTIONS(self):
        """Handle CORS preflight requests."""
        self.send_response(200)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "POST, GET, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()

def find_free_port(start_port=DEFAULT_PORT, max_tries=20):
    for port in range(start_port, start_port + max_tries):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(("", port))
                return port
            except OSError:
                continue
    return start_port

def run():
    os.chdir(DIRECTORY)
    port = find_free_port(DEFAULT_PORT)
    
    socketserver.TCPServer.allow_reuse_address = True
    
    try:
        with socketserver.TCPServer(("", port), MediAgentHandler) as httpd:
            url = f"http://localhost:{port}/index.html"
            print("=" * 65)
            print("  MediAgent-KG Web Application Server - Real AI Backend Active")
            print("  Sinh vien: Le Quoc Cuong (MSSV: 4651050031)")
            print("  Giang vien huong dan: TS. Le Quang Hung")
            print("  Engine: Clinical Decision Support & Bayesian Inference Active")
            print("=" * 65)
            print(f"  >>> Web dang chay tai: {url}")
            print("  >>> Da tu dong mo trinh duyet!")
            print("  (Nhan Ctrl+C hoac dong cua so nay de tat server)")
            print("=" * 65)
            
            try:
                webbrowser.open(url)
            except Exception:
                pass
                
            httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nDa dung server thanh cong.")
    except Exception as e:
        print(f"\nLoi khoi dong server: {e}")

if __name__ == "__main__":
    run()
