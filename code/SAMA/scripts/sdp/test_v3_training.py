"""Check complete source coverage and constrained answer decoding before GPU work."""
import unittest
from finetune_8b_v3 import schedule,allowed_category_tokens,category_processor


class TrainingTests(unittest.TestCase):
    def test_every_source_receives_direct_visual_supervision(self):
        rows=[dict(id=str(i),class_id=f'SDP-{i%20+1:02d}') for i in range(122)]
        planned=schedule(rows,128)
        direct=[r for r,t in planned if t==-1]
        self.assertEqual(len(planned),512)
        self.assertEqual(len(direct),384)
        self.assertEqual({r['id'] for r in rows},{r['id'] for r in direct})
        self.assertEqual(planned,schedule(rows,128))

    def test_decoding_permits_only_complete_category_tokens_then_end(self):
        answers=[[4,5,10],[4,5,11],[4,6]]
        self.assertEqual(allowed_category_tokens([],answers,1,2),[4])
        self.assertEqual(allowed_category_tokens([1,4,5],answers,1,2),[10,11])
        self.assertEqual(allowed_category_tokens([4,6],answers,1,2),[2])
        with self.assertRaises(ValueError):allowed_category_tokens([4,9],answers,1,2)

    def test_constraints_work_with_empty_input_ids_from_embeddings_generation(self):
        import torch
        from transformers import GPT2Config,GPT2LMHeadModel
        torch.set_num_threads(2)
        model=GPT2LMHeadModel(GPT2Config(n_layer=1,n_head=1,n_embd=8,vocab_size=32,
            bos_token_id=1,eos_token_id=2,pad_token_id=0)).eval()
        with torch.no_grad():
            output=model.generate(inputs_embeds=torch.randn(1,4,8),attention_mask=torch.ones(1,4,dtype=torch.long),
                max_new_tokens=4,do_sample=False,logits_processor=[category_processor([[4,5],[4,6]],1,2)])
        self.assertIn(output[0].tolist(),[[4,5,2],[4,6,2]])


if __name__=='__main__':unittest.main()
