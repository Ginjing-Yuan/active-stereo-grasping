from pathlib import Path
import numpy as np, json,csv,sys,cv2
D=Path(__file__).resolve().parent
root=D/'active30'
base=D/'apple30'
def read(p):return json.loads(p.read_text())
def audit(d,stage):
    if 'lift' not in stage:return None
    eye=np.array([.13,-1.42,1.59]);z=np.array([-.035,-.10,.97])-eye;z/=np.linalg.norm(z)
    x=np.cross([0,0,1],z);x/=np.linalg.norm(x)
    q=np.array(stage['lift']['tcp'])-eye
    pix=np.array([479.5,319.5])-480/np.tan(np.deg2rad(24.5))*np.array([x@q,np.cross(z,x)@q])/(z@q)
    img=cv2.imdecode(np.fromfile(d/'lift.png',np.uint8),1)
    b,g,r=cv2.split(img.astype(float))
    y,x=np.ogrid[:640,:960]
    mask=((r>60)&(r>1.8*g)&(r>1.6*b)&((x-pix[0])**2+(y-pix[1])**2<3600)).astype('uint8')
    n,_,stats,c=cv2.connectedComponentsWithStats(mask)
    if n<2:return 999
    j=1+np.argmax(stats[1:,4])
    return float(np.linalg.norm(c[j]-pix)) if stats[j,4]>60 else 999
def rnd(x):return '' if x is None else round(float(x),3)
def vec(x):return [rnd(i*1000) for i in x] if x else ['']*3
levels=['首次 800','多尺度','局部放大','第 1 次换位','第 2 次换位']
def level(t):return t['view']+2 if t['view'] else dict(first=0,multi=1,crop=2)[t['stage']]
status=dict(completed='完成',low_confidence='置信度不足',no_detection='未检出',no_xyz='未形成坐标',grip_abort='开度异常',planning_failure='规划拒绝',placement_failure='放置失败')
records=[];rows=[];events=[]
for file in sorted(root.glob('??/record.json')):
    d=file.parent
    old=read(base/d.name/'record.json')
    r=read(file);e=r['estimate']
    assert r['initial']==old['initial']
    seq=read(d/'search.json')
    groups={level(t) for t in seq}
    movements=seq[-1]['view']
    assert movements<=2
    for i in range(movements+1):
        v=d/f'view{i}'
        cal=read(v/'calibration.json')
        assert abs(cal['baseline_m']-.12)<1e-6
        for k in ('left.png','right.png','disparity.png','world_xyz_m.npy'):assert (v/k).is_file()
        if i==0:assert np.array_equal(np.load(v/'Left.npy'),np.load(base/d.name/'Left.npy'))
    for i,t in enumerate(seq):
        assert (d/f"view{t['view']}"/f"{t['stage']}{t['size']}.png").exists()
        good=any(c['confidence']>=.4 and c['xyz_m'] for c in t['candidates'])
        if good:assert i==len(seq)-1
        events.append([r['id'],i+1,t['view'],t['stage'],t['size'],str(t['roi']),max([c['confidence'] for c in t['candidates']],default=''),int(good)])
    L={a['stage']:a for a in read(d/'stages.json')} if (d/'stages.json').exists() else {}
    dist=audit(d,L);lift=dist is not None and dist<40 and .058<L['lift']['width']<.079
    selected=level(e) if e and e['confidence']>=.4 else -1
    group=levels[selected] if selected>=0 else '未通过'
    rows.append([r['id'],int(old['success']),status[r['status']],group,movements,len(seq),e['size'] if e else '',e['confidence'] if e else '',*vec(r['initial']),*vec(e['xyz_m'] if e else None),rnd(r['loc_mm']),int(bool(r['sim_s'])),int(lift),int(r['success']),*vec(r['final']),rnd(r['release_xy_mm']),rnd(r['vision_s']),rnd(r['action_wall_s']),rnd(r['wall_s']),rnd(r['sim_s']) if r['sim_s'] else '',rnd(dist),r['detail']])
    records.append(dict(**r,old=old,seq=seq,groups=groups,selected=selected,group=group,moves=movements,lift=lift))
def export(name,head,data):
    with (root/name).open('w',encoding='utf-8-sig',newline='') as fp:
        w=csv.writer(fp);w.writerow(head.split());w.writerows(data)
export('trials.csv','轮次 基线成功 结果 通过阶段 移动次数 推理次数 估计输入尺寸 置信度 初始Xmm 初始Ymm 初始Zmm 估计Xmm 估计Ymm 估计Zmm 定位误差mm 出手 抬升 任务成功 终点Xmm 终点Ymm 终点Zmm 放置误差mm 视觉耗时s 动作耗时s 总耗时s 仿真时间s 抬升验证偏差px 异常',rows)
export('attempts.csv','轮次 复检序号含首检 移动次数 方法 输入尺寸 裁剪框xyxy 苹果最高置信度 通过',events)
for row in rows:print(row[:8],row[14:18],row[21])
def count(k):return sum(bool(r[k]) for r in records)
def stats(rr,k):
    a=[r[k] for r in rr if r[k]!=None]
    return [len(a)]+[rnd(f(a)) for f in [np.mean,np.median,np.min,np.max]] if a else [0,None,None,None,None]
summary=[]
for i,name in enumerate(levels):
    group=[r for r in records if r['selected']==i]
    summary.append([name,sum(i in r['groups'] for r in records),len(group),sum(r['success'] for r in group)])
print(summary)
print(len(records),count('sim_s'),count('lift'),count('success'))
ok=[r for r in records if r['success']]
for k in ['loc_mm','release_xy_mm','vision_s','action_wall_s','wall_s']:print(k,stats(records,k),stats(ok,k))

if len(records)!=30:sys.exit()
assert len(set(r['id'] for r in records))==30
baseok=sum(r['old']['success'] for r in records)
gained=sum(r['success'] and not r['old']['success'] for r in records)
lost=sum(not r['success'] and r['old']['success'] for r in records)
ratio=lambda a,b:f'{a/b:.1%}' if b else '—'
metric=lambda rr,k:f"{stats(rr,k)[1]:.2f}" if stats(rr,k)[0] else '—'
page="""<!doctype html><html lang="zh"><meta charset="utf-8"><title>双目主动复检实验</title><style>
body{font:16px/1.7 'Microsoft YaHei',sans-serif;background:#f2f5f6;color:#173449;max-width:1130px;margin:auto;padding:30px}section,details{background:white;padding:20px 28px;margin:16px 0;border-radius:12px}h2{font-size:20px;margin:4px 0 12px}small{color:#526571}a{color:#006b69}table{border-collapse:collapse;width:100%;font-size:14px}td,th{padding:7px;text-align:right;border-bottom:1px solid #e2eaeb}td:first-child,th:first-child{text-align:left}th{background:#e6eff1}summary{cursor:pointer}b{color:#007570}strong{font-size:30px;display:block}span{display:inline-block;margin-right:5%}img{width:100%}figure{margin:5px;width:30%;display:inline-block;vertical-align:top}figcaption{font-size:13px}.bad{color:#bb4024}svg{width:100%;max-height:390px}details{break-inside:avoid}summary:hover{color:#008080}</style>
<small>FRANKA PANDA　/　双目视觉　/　同位置配对实验</small><h1>主动复检能找回多少次抓取机会？</h1>"""
page+=f"""<section><span>固定视角基线<strong>{baseok}/30</strong></span><span>主动复检成功<strong>{len(ok)}/30</strong></span><span>成功率<strong>{ratio(len(ok),30)}</strong></span><span>变化（百分点）<strong>+{(len(ok)-baseok)/.3:.1f}</strong></span>
<p>相同 30 个初始位置，首张左图逐像素核对。原先未完成、本次完成 {gained} 轮，反向变化 {lost} 轮。出手 {count('sim_s')} 轮，抬升成功 {count('lift')} 轮，完成并稳定放置 {len(ok)} 轮。</p>
<a href="trials.csv">逐轮数据</a>　<a href="attempts.csv">逐次推理记录</a>　<a href="plan.json">位置清单</a></section>"""
def table(head,lines):
    return '<table><tr>'+''.join(f'<th>{x}</th>' for x in head.split())+'</tr>'+''.join('<tr>'+''.join(f'<td>{x if x!="" else "—"}</td>' for x in row)+'</tr>' for row in lines)+'</table>'
page+='<section><h2>各阶段贡献</h2>'
lines=[];total=0
for i,(name,n,passed,success) in enumerate(summary):
    total+=success
    subset=[r for r in records if r['selected']==i]
    lines.append([name,n,passed,success,total,metric(subset,'vision_s')])
page+=table('首次通过的阶段 进入轮数 通过轮数 放置成功 累计成功 通过组视觉均秒',lines)
page+='<p>每个视角依次使用 800、512、640 的全图输入，再对最大红色候选周围的 512×512 区域用 640 输入推理。掩膜还原至原图后用 StereoSGBM 点云和贴桌球面拟合。未检出、低于 0.40 或没有可用三维坐标时继续搜索。最多 3 个视角、12 次推理，每轮只尝试一次机械抓取。</p>'
page+='<p>视角 0 为原左前方，相机架第 1 次切换至前方，第 2 次切换至左侧高位。保持 120 mm 基线、平行光轴，按当前外参重新定位。换位为仿真中直接切换双目架位姿，不含实体移动时间。阶段贡献依赖于先后顺序。</p></section>'
page+='<section><h2>误差与执行时间</h2>'
lines=[]
for name,key,subset in [('有坐标的三维误差 mm','loc_mm',records),('完成组定位误差 mm','loc_mm',ok),('成功放置水平误差 mm','release_xy_mm',ok),('视觉耗时 s','vision_s',records),('动作耗时 s','action_wall_s',records),('全部总耗时 s','wall_s',records),('成功组总耗时 s','wall_s',ok)]:
    lines.append([name,*stats(subset,key)])
page+=table('指标 轮数 均值 中位数 最小 最大',lines)
page+='<p>耗时按本机墙钟从采图至动作结束或拒绝执行计算，含保存开销，不含启动和重置。抓取控制只接收苹果视觉估计，桌面高度 760 mm 和右桌目标 (220, −90) mm 预设。初始和最终真值仅供评估。通过抬升图像与夹爪开度复核，最终要求完成动作、位于右桌、水平误差小于 30 mm、中心高度 785–810 mm、速度低于 10 mm/s。</p></section>'
page+='<section><h2>未完成的轮次</h2>'
for r in records:
    if r['success']:continue
    e=r['estimate']
    msg=f"最高有效分数 {e['confidence']:.4f}，事后定位误差 {r['loc_mm']:.2f} mm" if e else '无可用三维估计'
    page+=f"<p>第 {r['id']} 轮 · {status[r['status']]}，换位 {r['moves']} 次，推理 {len(r['seq'])} 次。{msg}。</p>"
page+='<p>分类分数和定位误差衡量不同问题。未通过门槛的候选没有执行抓取，因此不能作为成功样本。红色裁剪策略针对本场景的红苹果，未验证其他颜色、多个红物体或随机光照。与原实验同位置比较，不能代表新位置上的泛化表现。</p></section>'
page+='<section><h2>逐轮结果</h2>'
page+=table('编号 原结果 新结果 阶段 移动 推理 置信度 定位mm 放置mm 耗时s',[[f'<a href="#t{row[0]}" onclick="document.getElementById(&quot;t{row[0]}&quot;).open=true">{row[0]:02}</a>','成功' if row[1] else '失败',*row[2:6],row[7],row[14],row[21],row[24]] for row in rows])
page+='</section><h2>实验记录 · 展开查看每次复检</h2>'
for r in records:
    i=r['id'];d=f'{i:02}';folder=root/d
    page+=f"""<details id="t{i}"><summary>第 {d} 轮　{r['group']}　<b class="{'ok' if r['success'] else 'bad'}">{status[r['status']]}</b></summary>
<p><a href="{d}/record.json">评估</a>　<a href="{d}/search.json">候选坐标与裁剪框</a>　初始坐标 {vec(r['initial'])} mm</p>"""
    for t in r['seq']:
        name=f"{d}/view{t['view']}/{t['stage']}{t['size']}.png"
        label='局部' if t['stage']=='crop' else '全图'
        score=max([c['confidence'] for c in t['candidates']],default='未检出')
        page+=f"""<figure><a href="{name}"><img loading="lazy" src="{name}"></a><figcaption>视角 {t['view']} · {label} {t['size']} · {score}</figcaption></figure>"""
    page+='<br>'
    for fn,desc in [('located','最终估计'),('close','闭合'),('lift','抬升'),('carry','跨桌'),('retreat','撤离')]:
        if (folder/(fn+'.png')).exists():page+=f'<figure><a href="{d}/{fn}.png"><img loading="lazy" src="{d}/{fn}.png"></a><figcaption>{desc}</figcaption></figure>'
    page+='</details>'
(root/'report.html').write_text(page+'</html>',encoding='utf8')
print('gain/loss',gained,lost)
