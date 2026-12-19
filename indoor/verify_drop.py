"""Post-run evaluator only, called after release, retreat and settling."""
import numpy as np,json
from pathlib import Path
def check(s,drop,folder=None):
    h=s.getObject('/Apple')
    final=np.array(s.getObjectPosition(h,s.handle_world))
    speed=np.linalg.norm(s.getObjectVelocity(h)[0])
    err=np.linalg.norm(final[:2]-drop[:2])
    ok=bool(.06<final[0]<1.04 and abs(final[1])<.46 and .785<final[2]<.81 and speed<.01 and err<.03)
    report=dict(success=ok,final_m=final.tolist(),horizontal_error_mm=float(err*1000),speed_m_s=float(speed))
    print('POST CHECK',report,flush=True)
    ((folder or Path(__file__).parent/'pick')/'check.json').write_text(json.dumps(report,indent=2))
    if not ok:raise RuntimeError('Placement check failed')
    return report
