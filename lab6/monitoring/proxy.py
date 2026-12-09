"""Forward two local-only ports to monitoring in the k3s network namespace."""
import os,select,socket,threading
host=os.environ['NODE_IP']
def handle(c,port):
 try:
  s=socket.create_connection((host,port),timeout=5);s.settimeout(None)
  with c,s:
   while True:
    readable,_,_=select.select([c,s],[],[],60)
    if not readable:break
    for source in readable:
     data=source.recv(65536)
     if not data:return
     (s if source is c else c).sendall(data)
 except OSError: c.close()
def listen(port):
 s=socket.socket();s.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1);s.bind(('0.0.0.0',port));s.listen(128)
 while True:
  c,_=s.accept();threading.Thread(target=handle,args=(c,port),daemon=True).start()
for p in (3000,9090):threading.Thread(target=listen,args=(p,),daemon=True).start()
threading.Event().wait()
