import hashlib, re, json, csv, subprocess, os
from pathlib import Path
Z=Path('analysis_outputs/gp_functional_v7')
def run():
    for f in [*Z.glob('registration*.sha256'),Z/'protocol_full.sha256']:
        subprocess.run(['sha256sum','--strict','--check','--quiet',f.name],cwd=Z,check=True)
    parts=[(Z/f'part_{i}.txt').read_text() for i in range(1,9)]
    for i,t in enumerate(parts,1):
        assert t.startswith(f'BEGIN_PROTOCOL_V7_PART_{i}_OF_8\n') and t.endswith(f'END_PROTOCOL_V7_PART_{i}_OF_8')
        assert hashlib.sha256(t.encode()).hexdigest()==json.loads((Z/f'registration_part_{i}.json').read_text())['sha256']
    for i in [2,5]:
        assert ''.join(parts[i-1:i+2])==(Z/f'message_parts_{i}_to_{i+2}.txt').read_text()
    end='END_PROTOCOL_GP_FUNCTIONAL_V7'
    s=(Z/'protocol_full.txt').read_text()
    goal=(Z/'goal.txt').read_text()
    assert s=='\n'.join(parts)+'\n'+end and parts[-1]+'\n'+end+goal==(Z/'message_8_goal.txt').read_text() and goal.startswith('/goal ')
    specs={'section':(r'^(\d\d)\. ',[f'{x:02d}' for x in range(18)]),'track':(r'^\d\d\. Track ([A-F])$',list('ABCDEF')),'hypothesis':(r'^(H\d+) ',[f'H{x}' for x in range(1,9)]),'secondary':(r'^(S\d+) ',[f'S{x}' for x in range(1,13)]),'table':(r'^(\d\d) ',[f'{x:02d}' for x in range(1,25)]),'question':(r'^(\d+) ',[str(x) for x in range(1,31)]),'level':(r'^Level (\d) ',list('123456')),'core':(r'^(Q\d) ',[f'Q{x}' for x in range(1,8)])}
    info={'parts':8,'goal':True,'end':True,'join_between_parts':'LF, raw messages retained separately','sha256':hashlib.sha256(s.encode()).hexdigest()}
    for k,(regex,targets) in specs.items():
        section=s.split('16. 最终研究报告\n')[1].split('17. 最终聊天回答要求')[0] if k=='table' else s.split('17. 最终聊天回答要求')[1] if k=='question' else s
        matches=re.findall(regex,section,re.M)
        assert matches==targets,(k,matches)
        info[k]=matches
    rows=[]
    for i,part in enumerate(parts,1):
        for l,line in enumerate(part.splitlines(),1):
            if not line:continue
            if re.match(r'^\d+\. ',line):section=line[:2]
            rows.append([i,l,section if 'section' in locals() and isinstance(section,str) and len(section)==2 else '',line])
    info['lines_nonempty']=len(rows)
    print({k:len(v) if isinstance(v,list) else v for k,v in info.items()})
    if not (Z/'protocol_status.json').exists():
        with open(Z/'protocol_coverage.csv','x') as f:csv.writer(f).writerows([['part','line','section','text']]+rows)
        with open(Z/'protocol_status.json','x') as f:json.dump(info,f,ensure_ascii=False,indent=2)
        files=sorted([*Z.glob('registration*'),*Z.glob('part_*.txt'),*Z.glob('message*.txt'),*Z.glob('protocol*'),Z/'goal.txt'])
        with open(Z/'intake.sha256','x') as f:
            for p in files:
                p.chmod(0o444)
                f.write(hashlib.sha256(p.read_bytes()).hexdigest()+'  '+p.name+'\n')
        (Z/'intake.sha256').chmod(0o444)
    subprocess.run(['sha256sum','--strict','--check','--quiet','intake.sha256'],cwd=Z,check=True)
if __name__=='__main__':run()
