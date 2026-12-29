from .base import *
def pipeline(sets,plan,cores=False):
    tasks=[]
    for tag in sets:
        if cores:tasks+=plan([tag],'panels net' + ('' if tag=='novel' else ' challenge')+' lines resources')
        tasks+=plan([tag],'anchors design account shared bounds')+['paired infer '+tag,'bank '+tag]
        if tag!='dev':tasks+=['edit '+tag]
        tasks+=['paired price '+tag,'continuations '+tag] if tag!='dev' else ['paired price '+tag]
    return tasks
def dispatch(command,execute,plan):
    if command=='pairdev':tasks=pipeline(['dev','cal'],plan)
    elif command=='prepare':tasks=pipeline(['pilot','dev','cal'],plan)
    elif command=='diagnose':tasks=pipeline(['pilot'],plan)
    elif command in ('run','resume','verify','lock','report','expand'):
        from .formal import schedule
        tasks=schedule(command,plan)
    else:raise ValueError(command)
    execute(command,tasks)
