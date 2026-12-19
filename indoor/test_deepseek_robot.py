"""Local contract tests. No external requests."""
import unittest,json
from unittest.mock import patch
import deepseek_robot as agent

def call(name,**args):
    return {"type":"function","function":{"name":name,"arguments":json.dumps(args)}}

class Router(unittest.TestCase):
    @patch("deepseek_robot.requests.post")
    def test_route(self,post):
        post.return_value.status_code=200
        post.return_value.json.return_value={"choices":[{"finish_reason":"tool_calls","message":{"tool_calls":[call('locate',target='Mug')]}}]}
        self.assertEqual(agent.route('定位杯子','dummy'),dict(name='locate',target='Mug'))
        self.assertEqual(post.call_args.kwargs['json']['messages'][-1]['content'],'定位杯子')
    def test_reject(self):
        for calls in [[],[call('execute')],[call('transfer_apple',target='Apple',destination='right_table',xyz=[0,0,0])],
            [call('transfer_apple',target='Banana',destination='right_table')],[call('locate',target='Apple')]*2]:
            with self.assertRaises(ValueError):agent.parse(dict(tool_calls=calls))
    @patch("deepseek_robot.requests.post")
    def test_no_fallback(self,post):
        post.return_value.status_code=401
        with self.assertRaises(RuntimeError):agent.route('test','invalid')
if __name__=='__main__':unittest.main()
