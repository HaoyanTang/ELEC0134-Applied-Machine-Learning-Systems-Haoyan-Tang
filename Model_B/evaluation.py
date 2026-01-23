from src.data import cnn_data_load as data
import src.visulization.plotepochs as pe
import src.visulization.heatmap as hm

df = data.load_model_collection()
plot = pe.plot_epochs(df, depth=3, splits=(0.33, 0.34, 0.33)) #cost evaluation
hm.plot_heatmap_depth_splits(df, epo=20, metric="precision") #model capacity evaluation
