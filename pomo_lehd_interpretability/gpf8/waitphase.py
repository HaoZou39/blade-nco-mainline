"""Wait for a terminal event using inotify through libc. No active log reading."""
from .base import *
import ctypes,select
def waitphase(key):
    until=time.time()+7200;f=Z/'status.json';d=Z/'logs/ok'/f'{key}.json'
    libc=ctypes.CDLL(None)
    fd=libc.inotify_init1(os.O_NONBLOCK)
    libc.inotify_add_watch(fd,os.fsencode(Z),0x80)
    while True:
        z=read(f)
        deadline=min(until,datetime.datetime.fromisoformat(z['utc']).timestamp()+240)
        if d.is_file() or z.get('failed') or z.get('phase_done') or time.time()>=deadline:print(z);break
        if select.select([fd],[],[],max(0,deadline-time.time()))[0]:os.read(fd,65536)
if __name__=='__main__':waitphase(sys.argv[1])
