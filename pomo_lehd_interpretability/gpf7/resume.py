"""Wait for a completed stage or a state change, no active polling of logs."""
import ctypes,os,sys,select,struct,time,json
from . import Z
def main(files,seconds):
    lib=ctypes.CDLL(None);fd=lib.inotify_init1(os.O_NONBLOCK)
    assert fd>=0
    names={lib.inotify_add_watch(fd,os.fsencode(p.parent),128|8):p for p in files}
    end=time.monotonic()+seconds
    def status():
        result=[]
        for p in files:
            q=json.loads(p.read_bytes());result.append({key:q.get(key) for key in ('status','current','now','unit')})
        return result
    first=status()
    if any(x['status']=='failed' for x in first):print(first);return
    while time.monotonic()<end:
        if all(q['status']=='done' for q in first):break
        if not select.select([fd],[],[],max(.1,end-time.monotonic()))[0]:break
        data=os.read(fd,65536);off=0;found=False
        while off<len(data):
            wd,event,cookie,n=struct.unpack_from('iIII',data,off);off+=16
            if data[off:off+n].split(b'\x00')[0]==os.fsencode(names[wd].name):found=True
            off+=n
        if found:
            state=status()
            if any(q['status'] in ('failed','dependency_failed') for q in state) or all(q['status']=='done' for q in state):break
    print(status())
if __name__=='__main__':main([Z/n/'queue_status.json' for n in sys.argv[2:]],int(sys.argv[1]))
