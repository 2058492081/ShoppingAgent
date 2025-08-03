from transformers import AlbertForSequenceClassification, BertTokenizer, BertTokenizerFast
import torch

class LogisticRouter:
    def __init__(self):
        self.model = AlbertForSequenceClassification.from_pretrained("D:/Univ/shoppingTalkClassifier/results/checkpoint-50")
        self.tokenizer = BertTokenizerFast.from_pretrained("clue/albert_chinese_tiny")
        self.model.eval()
    
    def predict(self, text: str):
        inputs = self.tokenizer(text, return_tensors="pt", truncation=True, padding=True, max_length=128)
        with torch.no_grad():
            outputs = self.model(**inputs)
            probs = torch.nn.functional.softmax(outputs.logits, dim=-1)
            pred_label = torch.argmax(probs, dim=-1).item()
        return pred_label # 1代表与产品有关，0代表闲聊