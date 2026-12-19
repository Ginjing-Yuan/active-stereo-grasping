"""DeepSeek tool routing for the local IndoorStereo simulation only."""
import argparse, getpass, json, math, os, sys, time
from datetime import datetime
from pathlib import Path
import requests

D = Path(__file__).resolve().parent
API = "https://api.deepseek.com/chat/completions"
MODEL = os.getenv("DEEPSEEK_MODEL", "deepseek-flash")
OBJECTS = ["Apple", "Mug", "Banana", "Pen", "All"]
SYSTEM = """你是桌面机械臂仿真任务路由器。只选择一个函数。仅找、观察、定位、询问位置时调用 locate。
只有明确要求抓取或搬运苹果到右桌时才能调用 transfer_apple。不要把问句、否定、条件尚未满足、仅观察、其他物品、
指定位置或复杂多任务解释为搬运。视觉失败后自动换角度是允许的。无法处理时用简短中文说明或询问，不调用工具。
不输出代码、坐标或已成功的声明。所有目标坐标由本地视觉生成。"""

def tool(name, description, args):
    return {"type":"function","function":{"name":name,"description":description,
        "parameters":{"type":"object","properties":{k:{"type":"string","enum":v} for k,v in args.items()},
                      "required":list(args),"additionalProperties":False}}}

TOOLS = [tool("locate","只观察并返回目标位置，All 表示查看桌面全部物体。",{"target":OBJECTS}),
         tool("transfer_apple","双目定位苹果并抓取到右桌，最多换位两次。",{"target":["Apple"],"destination":["right_table"]})]

def parse(message):
    calls = message.get("tool_calls") or []
    if not calls:
        raise ValueError(message.get("content") or "没有可执行的任务")
    if len(calls)!=1 or calls[0].get("type")!="function":
        raise ValueError("一次只能执行一个任务")
    fn=calls[0]["function"]
    args=json.loads(fn["arguments"])
    for item in TOOLS:
        spec=item["function"]
        if fn["name"]!=spec["name"]:continue
        props=spec["parameters"]["properties"]
        if isinstance(args,dict) and args.keys()==props.keys() and all(args[k] in props[k]["enum"] for k in props):
            return {"name":fn["name"],**args}
    raise ValueError("工具名或参数超出允许范围，未执行")

def route(command,key):
    response=requests.post(API,headers={"Authorization":"Bearer "+key},
        json={"model":MODEL,"thinking":{"type":"disabled"},"tools":TOOLS,
              "messages":[{"role":"system","content":SYSTEM},{"role":"user","content":command}]},
        timeout=(10,60),allow_redirects=False)
    if response.status_code!=200:
        raise RuntimeError(f"DeepSeek HTTP {response.status_code}，请检查密钥、余额、模型名或网络")
    choice=response.json()["choices"][0]
    if choice.get("finish_reason") not in ("tool_calls","stop"):
        raise ValueError("模型未完整返回，停止执行")
    return parse(choice["message"])

def write(path,obj):
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding="utf8")

def execute(plan,folder):
    import bench_session as env
    s=env.s
    try:
        s.loadScene(env.data)
        target=plan["target"]
        if target!="Apple":
            env.out=folder
            env.capture()
            env.predict(folder)
            found=json.loads((folder/"predictions.json").read_text())
            if target!="All":found={target:found[target]} if target in found else {}
            return {"status":"已定位" if found else "未检出","objects":found}
        from active_search import search
        est,_=search(env,folder)
        write(folder/"estimate.json",est)
        if not est or est["confidence"]<.4:
            return {"status":"定位置信度不足，未执行动作","candidate":est}
        xyz=est["xyz_m"]
        if len(xyz)!=3 or not all(map(math.isfinite,xyz)):
            raise ValueError("无效坐标")
        print("双目估计（米）",xyz,"置信度",est["confidence"],flush=True)
        if plan["name"]=="locate":
            return {"status":"已定位","Apple":est}
        if plan!={"name":"transfer_apple","target":"Apple","destination":"right_table"}:
            raise ValueError("禁止执行未知操作")
        drop=env.run(s,est,folder)
        # Evaluation starts only after release, retreat and settling.
        from verify_drop import check
        return check(s,drop,folder)
    finally:
        if s.getSimulationState()!=0:
            s.stopSimulation()
            s.setStepping(False)
            for _ in range(150):
                if s.getSimulationState()==0:break
                time.sleep(.05)
        s.quitSimulator()
        env.proc.wait(timeout=20)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command",nargs="?")
    parser.add_argument("--plan-only",action="store_true",help="只请求 DeepSeek 解析指令")
    parser.add_argument("--demo",choices=["locate","transfer"],help="明确绕过云端，测试预设工具调用")
    args=parser.parse_args()
    if args.demo:
        if args.command:parser.error("离线演示不接受自然语言指令")
        print("离线演示，未调用 DeepSeek")
        transfer=args.demo=="transfer"
        fn={"name":"transfer_apple" if transfer else "locate",
            "arguments":json.dumps({"target":"Apple","destination":"right_table"} if transfer else {"target":"All"})}
        plan=parse({"tool_calls":[{"type":"function","function":fn}]})
    else:
        command=(args.command or input("请输入仿真任务（指令文字将发送至 DeepSeek）\n> ")).strip()
        if not command:raise ValueError("指令为空")
        from robot_credentials import load_key
        key=os.getenv("DEEPSEEK_API_KEY","").strip() or load_key()
        if not key:
            if not sys.stdin.isatty():raise ValueError("请配置 DEEPSEEK_API_KEY")
            key=getpass.getpass("DeepSeek API Key（不回显、不保存）> ").strip()
        if not key:raise ValueError("缺少 DeepSeek API Key")
        print("DeepSeek",MODEL,flush=True)
        plan=route(command,key)
    print("工具计划",plan,flush=True)
    if args.plan_only:return
    folder=D/"deepseek_runs"/datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    folder.mkdir(parents=True)
    print("本轮目录",folder,flush=True)
    write(folder/"plan.json",{"model":None if args.demo else MODEL,"instruction":args.command if args.demo else command,"tool":plan})
    try:
        result=execute(plan,folder)
    except Exception as e:
        write(folder/"failure.json",{"error":str(e)})
        raise
    write(folder/"result.json",result)
    print(json.dumps(result,ensure_ascii=False,indent=2))

if __name__=="__main__":
    try:main()
    except Exception as e:
        print("任务停止",str(e),file=sys.stderr)
        sys.exit(1)
