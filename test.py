#from src.train import evaluate,train
from src.eval_metrics import *
from src.utils import *
from torch.utils.data import DataLoader
from torch import nn
from src.confusion_matrix_self import *
from sklearn.metrics import confusion_matrix
def eval(hyp_params, test_loader):
    txt1 = open('juzhen.txt','w')
    model = load_model(hyp_params, name=hyp_params.name)
    model.eval()
    loader = test_loader 
    total_loss = 0.0
    criterion = getattr(nn, hyp_params.criterion)()
    results = []
    truths = []

    with torch.no_grad():
        for i_batch, (batch_X, batch_Y, batch_META) in enumerate(loader):
            sample_ind, text, audio, vision,new_model = batch_X
            eval_attr = batch_Y.squeeze(dim=-1) # if num of labels is 1
            
            if hyp_params.use_cuda:
                with torch.cuda.device(0):
                    text, audio, vision,new_model, eval_attr = text.cuda(), audio.cuda(), vision.cuda(),new_model.cuda(), eval_attr.cuda()
                        
            batch_size = text.size(0)
            '''    
            if (ctc_a2l_module is not None) and (ctc_v2l_module is not None):
                ctc_a2l_net = nn.DataParallel(ctc_a2l_module) if batch_size > 10 else ctc_a2l_module
                ctc_v2l_net = nn.DataParallel(ctc_v2l_module) if batch_size > 10 else ctc_v2l_module
                audio, _ = ctc_a2l_net(audio)     # audio aligned to text
                vision, _ = ctc_v2l_net(vision)   # vision aligned to text
            '''    
            net = nn.DataParallel(model) if batch_size > 10 else model
            preds, _ = net(text, audio, vision,new_model)
            if hyp_params.dataset == 'iemocap':
                preds = preds.view(-1, 2)
                eval_attr = eval_attr.view(-1)
            total_loss += criterion(preds, eval_attr).item() * batch_size

                # Collect the results into dictionary
            results.append(preds)
            truths.append(eval_attr)
                
    avg_loss = total_loss / hyp_params.n_test 

    results = torch.cat(results)
    truths = torch.cat(truths)
    confusion_matrix_our(results,truths)
    txt1.write(str(results)+'\n'+str(truths))

    if hyp_params.dataset == 'mosi':
        eval_mosi(results, truths, True)
    return avg_loss, results, truths




