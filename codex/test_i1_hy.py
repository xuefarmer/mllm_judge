import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from PIL import Image
import i1_hy as hy


def result(text, valid=True):
    return dict(final=text,valid=valid,usage={'completion_tokens':3})


class PairedTest(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path=Path(tmp.name)
        self.prompts=json.loads(hy.PROMPTS.read_text())
        self.prompts.pop("extract_schema",None)  # legacy mock replies
        self.runpair=hy.Run(self.path,self.prompts,None)
        imgs=[]
        for n in range(3):
            p=self.path/f'{n}.png'
            Image.new('RGB',(3+n,4),'red').save(p)
            imgs.append([str(p)])
        self.t=dict(source='mmrb2',id='secret_id',prompt='first <image_0>',gold='B',
                    responses=['SECRET_A<image_0>','SECRET_B<image_0>'],criterion='logic',images=imgs)
        self.ex=result('{"anchor":"clock","attribute":"time","contrast":"different values"}')
        self.rw=result('{"aspect":"clock time","question":"What time is shown?"}')

    def test_panel_preserves_indices(self):
        items = list(map(json.loads,hy.ITEMS.read_text().splitlines()))
        ids = hy.panel_order(items,'debug8')
        self.assertEqual(ids,[82,5,87,176,46,41,179,124])
        self.assertEqual(sorted(hy.Counter(items[i]['source'] for i in ids).values()),[2]*4)
        with self.assertRaises(ValueError):
            hy.panel_order(items[::-1],'debug8')

    def test_stage_previews_reuse(self):
        with patch('builtins.print'), patch.object(hy,'call_hy',side_effect=[
                self.ex,self.rw,result('{"answer":"7:04"}'),result('Answer: A'),result('Answer: B')]) as api:
            hy.preview(self.runpair,[self.t],[0],'extract')
            self.assertEqual(api.call_count,1)
            self.assertFalse(api.call_args[0][1])
            self.assertFalse(api.call_args[0][2])
            hy.preview(self.runpair,[self.t],[0],'evidence')
            self.assertEqual(api.call_count,3)
            row=self.runpair.pair(0,self.t,'hy')
            self.assertEqual(api.call_count,5)
            self.assertEqual(row['i1'],'B')

    def test_grounded_debug8_contract(self):
        # Synthetic extractor outputs for contract testing, not predictions or labels.
        fixtures = {
            82: (1, 'REF on first bottle', 'location relative to body axis and neck',
                 'centerline of the bottle', 'left shoulder of the bottle'),
            5: (1, 'stringed instrument', 'visible interaction with a bow',
                None, 'the bow is drawn across the strings'),
            87: (1, 'collage', 'visible frame count', 'six frames', 'seven visible frames'),
            176: (1, 'clock face', 'time in hours and minutes', '7:04', '1:55'),
            46: (2, 'ear tip on viewer right', 'visible point label',
                 'point labeled **B**', 'point A is located'),
            41: (1, 'Female pie slice', 'printed percentage', '53.3%', '53.5%'),
            179: (1, 'roads connecting the houses', 'connectivity at the junction',
                  None, 'diagram shows a triangle'),
            124: (1, 'whole scene', 'visibility of a jar',
                  'jar is not visible', 'jar is on a desk')
        }
        items = list(map(json.loads, hy.ITEMS.read_text().splitlines()))
        prompts = json.loads(hy.PROMPTS.read_text())
        self.assertEqual(self.prompts['read'], prompts['read'])
        self.assertEqual(self.prompts['rewrite'], prompts['rewrite'])
        runner = hy.Run(self.path, prompts, None)
        ids = hy.panel_order(items, 'debug8')
        replies = []
        for i in ids:
            number, anchor, attr, a, b = fixtures[i]
            selection = dict(image_ids=[number],anchor=anchor,attribute=attr,
                             claim_A=a,claim_B=b,kind='conflict' if a and b else 'one_sided')
            replies.append(result(hy.dumps(selection)))
        with patch.object(hy,'call_hy',side_effect=replies) as api, patch('builtins.print'):
            hy.preview(runner,items,ids,'extract')
            self.assertEqual(api.call_count,8)
            for args, _ in api.call_args_list:
                self.assertEqual(args[1],())
                text=json.loads(args[0][1]['content'][0]['text'])
                self.assertEqual(set(text),{'criterion','task','responses','task_images'})
        with patch.object(hy,'call_hy',side_effect=[result('{}')]) as api:
            self.assertEqual(runner.evidence(124,items[124]), (None,'no_question'))
            payload=json.loads(api.call_args[0][0][1]['content'][0]['text'])
            self.assertEqual(set(payload['selection']), {'image_ids','anchor','attribute'})
            self.assertNotIn('desk',hy.dumps(payload))

    def test_invalid_extractor_contract(self):
        data=dict(task_images=2,responses=['near left','near right'])
        slot=dict(kind='conflict',anchor='landmark',attribute='position',image_ids=[1],
                  claim_A='near left',claim_B='near right')
        self.assertEqual(hy.grounded_selection('{}',data),{})
        for change in [dict(claim_A='near right'),dict(claim_A='invented'),
                       dict(kind='one_sided'),dict(claim_B=None),
                       dict(image_ids=[0]),dict(image_ids=[True]),dict(image_ids=[1,1]),
                       dict(image_ids=[3]),dict(anchor='<image_0>'),dict(attribute='Response A')]:
            with self.subTest(change=change), self.assertRaises(ValueError):
                hy.grounded_selection(hy.dumps(dict(slot,**change)),data)

    def test_bad_extract_retained_without_spoiling_rest(self):
        with patch('builtins.print'), patch.object(hy,'call_hy',side_effect=[
                result('{"anchor":"partial"}'),result('{}')]) as api:
            with self.assertRaises(RuntimeError):
                hy.preview(self.runpair,[self.t,self.t],[0,1],'extract')
            self.assertEqual(api.call_count,2)
        rows=json.loads((self.path/'extract.2.json').read_text())
        self.assertIsNone(rows[0]['selection'])
        self.assertIn('error',rows[0])
        self.assertEqual(rows[1]['selection'],{})

    def test_shared_pipeline(self):
        calls=[]
        replies=iter([result('Answer: A'),self.ex,self.rw,result('{"answer":"7:04"}'),result('Answer: B')])
        def api(messages,ims,judge):
            calls.append((messages,ims,judge))
            return next(replies)
        local=[]
        def fake_local(messages,ims,seed):
            local.append((messages,seed))
            return result('Answer: A')
        self.runpair.local=fake_local
        with patch.object(hy,'call_hy',api):
            row=self.runpair.pair(3,self.t,'hy')
            self.runpair.pair(3,self.t,'8B')
            self.assertEqual(row,self.runpair.pair(3,self.t,'hy'))
        self.assertEqual(len(calls),5)
        self.assertEqual([len(x[1]) for x in calls],[3,0,0,1,3])
        self.assertEqual([x.width for x in calls[0][1]],[3,4,5])
        self.assertNotIn('SECRET',hy.dumps(calls[3][0]))
        self.assertNotIn('contrast',hy.dumps(calls[3][0]))
        self.assertNotIn('secret_id',hy.dumps(calls[0][0]))
        self.assertEqual(local,[(calls[0][0],442006),(calls[4][0],442006)])
        parts=calls[4][0][1]['content'][:]
        self.assertIn('clock time — 7:04',parts.pop(-2)['text'])
        self.assertEqual(parts,calls[0][0][1]['content'])
        self.assertEqual(hy.summary([row],self.path,'hy')['overall']['rescued'],1)

    def test_prompt_change(self):
        with patch.object(hy,'call_hy',side_effect=[result('Answer: A'),self.ex,self.rw,
                                                   result('{"answer":"7:04"}'),result('Answer: B')]):
            self.runpair.pair(0,self.t,'hy')
        other=self.path/'new'
        other.mkdir()
        prompts=dict(self.prompts,read='new reader')
        changed=hy.Run(other,prompts,None,self.path)
        with patch.object(hy,'call_hy',side_effect=[result('{"answer":"1:55"}'),
                                                   result('Answer: A')]) as api:
            row=changed.pair(0,self.t,'hy')
            self.assertEqual(api.call_count,2)
            self.assertEqual(row['i1'],'A')
            costs=hy.summary([row],other,'hy')['stages']
            self.assertEqual(costs['base']['reused'],1)
            self.assertEqual(costs['read']['reused'],0)

    def test_abstain(self):
        with patch.object(hy,'call_hy',side_effect=[result('Answer: A'),self.ex,self.rw,
                                                    result('{"answer":"UNKNOWN"}')]):
            row=self.runpair.pair(0,self.t,'hy')
        self.assertEqual(row['state'],'unknown')
        self.assertEqual(row['base'],row['i1'])
        self.assertFalse((self.path/'0000.hy.i1.json').exists())

    def test_no_slot_and_bad_parse(self):
        with patch.object(hy,'call_hy',side_effect=[result('B'),result('{}')]):
            row=self.runpair.pair(2,self.t,'hy')
        self.assertEqual(row['state'],'no_slot')
        self.assertEqual(hy.metrics([row])['invalid'],{'base':1,'i1':1})

    def test_failure_persists(self):
        with patch.object(hy,'call_hy',side_effect=[result('partial',False)]) as api:
            for _ in range(2):
                with self.assertRaises(RuntimeError):
                    self.runpair.pair(1,self.t,'hy')
            self.assertEqual(api.call_count,1)
        with self.assertRaises(ValueError):
            hy.parse_stage('rewrite','{"question":"Is Response A correct?","aspect":"test"}')

    def test_custom_endpoint_key(self):
        with patch.dict(hy.os.environ,{'HY4_API_KEY':'fake'},clear=True):
            with patch.object(hy,'ENDPOINT','https://example.invalid'):
                self.assertIsNone(hy.api_key())
            with patch.object(hy,'ENDPOINT',hy.HY_ENDPOINT):
                self.assertEqual(hy.api_key(),'fake')

    def test_transfer16(self):
        items = list(map(json.loads,hy.ITEMS.read_text().splitlines()))
        ids = hy.panel_order(items,'transfer16')
        self.assertEqual(len(set(ids)),16)
        self.assertFalse(set(ids).intersection(hy.panel_order(items,'debug8')))
        self.assertEqual(sorted(hy.Counter(items[i]['source'] for i in ids).values()),[4]*4)

    def test_thinking_budget(self):
        with patch.object(hy,'AUX_THINK','1'),patch.object(hy,'AUX_LIMIT',16384), \
                patch.dict(hy.os.environ,I1_API_KEY='fake'),patch.object(hy.requests,'post') as post:
            post.return_value.status_code=200
            post.return_value.json.return_value={'choices':[{'message':{'content':'{}'},'finish_reason':'stop'}]}
            self.runpair.extract(1,self.t)
            payload=post.call_args[1]['json']
            self.assertTrue(payload['enable_thinking'])
            self.assertEqual(payload['max_tokens'],16384)
            self.assertNotIn('reasoning_effort',payload)

    def test_request(self):
        msg,ims=hy.judge_input(self.t)
        with patch.dict(hy.os.environ,I1_API_KEY='dummy'),patch.object(hy.requests,'post') as post:
            post.return_value.status_code=200
            post.return_value.json.return_value={'choices':[{'message':{'content':'Answer: A'},'finish_reason':'length'}]}
            self.assertFalse(hy.call_hy(msg,ims,True)['valid'])
            body=post.call_args[1]['json']
            self.assertEqual(body['messages'][0]['content'],hy.system)
            self.assertEqual(sum(p['type']=='image_url' for p in body['messages'][1]['content']),3)
            self.assertNotIn('dummy',hy.dumps(body))


if __name__=='__main__':
    unittest.main()
