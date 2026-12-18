import hashlib
import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace as S
ROOT=Path(__file__).resolve().parents[2]
RAPTOR_ROOT=ROOT/'methods'/'raptor'/'src'
sys.path.insert(0,str(RAPTOR_ROOT))
from raptor.EmbeddingModels import BaseEmbeddingModel
from raptor.tree_structures import Node,Tree
from raptor.tree_retriever import TreeRetriever,TreeRetrieverConfig
from raptor.cluster_tree_builder import ClusterTreeConfig

class Embed(BaseEmbeddingModel):
    def create_embedding(self,text):return [1.,0.]

class RAPTORReferenceTests(unittest.TestCase):
    def test_author_source_hashes(self):
        m=json.loads((RAPTOR_ROOT/'UPSTREAM.json').read_text())
        for f,h in m['sha256'].items():self.assertEqual(hashlib.sha256((RAPTOR_ROOT/f).read_bytes()).hexdigest(),h)
    def test_cluster_default_is_ten(self):
        import inspect
        self.assertEqual(inspect.signature(ClusterTreeConfig).parameters['reduction_dimension'].default,10)
    def test_more_than_five_nodes_under_token_budget(self):
        nodes={i:Node('two words',i,set(),{'EMB':[1.,i*.01]}) for i in range(10)}
        tree=Tree(nodes,{9:nodes[9]},{i:nodes[i] for i in range(9)},1,{0:list(nodes.values())[:9],1:[nodes[9]]})
        cfg=TreeRetrieverConfig(tokenizer=S(encode=lambda s:s.split()),embedding_model=Embed(),context_embedding_model='EMB')
        retriever=TreeRetriever(cfg,tree)
        selected,_=retriever.retrieve_information_collapse_tree('q',top_k=len(nodes),max_tokens=14)
        self.assertEqual(len(selected),7)
if __name__=='__main__':unittest.main()
