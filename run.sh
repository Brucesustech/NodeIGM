# NodeIGM-GCN
python main.py --dataset cora --backbone gcn --weight_decay 0 --dropout 0.6 --standard_weight 0.2 --degree_threshold 5 --combine_result --store
python main.py --dataset citeseer --backbone gcn --weight_decay 0 --dropout 0.6 --standard_weight 0.3 --degree_threshold 10 --combine_result --store
python main.py --dataset pubmed --backbone gcn --weight_decay 0 --dropout 0.2 --standard_weight 0.05 --degree_threshold 5 --combine_result --store
python main.py --dataset arxiv --backbone gcn --weight_decay 0.0005 --dropout 0.6 --standard_weight 10.0 --degree_threshold 50 --store
python main.py --dataset twitch --backbone gcn --weight_decay 0.0005 --dropout 0.9 --standard_weight 0.1 --degree_threshold 5 --store


# NodeIGM-GAT
python main.py --dataset cora --backbone gat --weight_decay 0 --dropout 0.6 --standard_weight 0.2 --degree_threshold 2 --combine_result --store
python main.py --dataset citeseer --backbone gat --weight_decay 0 --dropout 0.6 --standard_weight 0.5 --degree_threshold 2 --combine_result --store
python main.py --dataset pubmed --backbone gat --weight_decay 5e-5 --dropout 0.2 --standard_weight 0.5 --degree_threshold 5 --combine_result --store
python main.py --dataset arxiv --backbone gat --weight_decay 5e-4 --dropout 0.3 --standard_weight 10.0 --degree_threshold 30 --store
python main.py --dataset twitch --backbone gat --weight_decay 0.0001 --dropout 0.6 --standard_weight 0.05 --degree_threshold 5 --store




