import json
from pathlib import Path
import tensorflow as tf
import numpy as np
import time
import os
import keras_tuner as kt
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import json
import warnings
warnings.filterwarnings('ignore')


from config.settings import settings

tf.keras.utils.set_random_seed(42)

###Dataset Loading
loading_start_time=time.time()
try:
    data_dir=settings.DATADIR/'raw'
    models_dir=settings.BASEDIR/'models'
    if not os.path.exists(models_dir):
        models_dir.mkdir(parents=True,exist_ok=True)


    if os.path.exists(data_dir):
        folders=[f for f in os.listdir(data_dir)]
        if len(folders)>0:
            print((f"Path exists! found {len(folders)} sub-folders"))
            print("folder names")
            for f in folders:
                print(f" - {f}")
        else:
            print("folder is empty")
    else:
        print(f"Error : path {data_dir} does not exist")
except Exception as e:
    print(f"Error : {e}")

try:
    train_ds,val_ds=tf.keras.utils.image_dataset_from_directory(
        data_dir,
        labels='inferred',
        label_mode='int',
        batch_size=8,
        image_size=settings.CLASSIFIER_IMG_SIZE,
        shuffle=True,
        seed=42,
        validation_split=0.20,
        subset='both'
    )

    class_names=train_ds.class_names
    num_classes=len(class_names)
except Exception as e:
    print(f"Error : {e}")

print("--------------Dataset-INFO------------------------")
print(f"Training Batches: {len(train_ds)} | Validation Batches: {len(val_ds)}")
print(f"Total_classes : {num_classes} : {class_names}")

print(f"-----------INFO-Random data check-----------------")
try:

    plt.figure(figsize=(10,10))
    for idx,(image,label) in enumerate(train_ds.take(3)):
        plt.subplot(3,1,idx+1)
        plt.imshow(image[0].numpy().astype('uint8'))
        plt.title(class_names[label[0].numpy()],fontsize=9)
        plt.axis('off')
    plt.tight_layout()
    plt.show()
except Exception as e:
    print(f"Error : {e}")

# Save class index mapping for the API inference engine
try:
    labels_path=models_dir/'labels'
    if not os.path.exists(labels_path):
        labels_path.mkdir(parents=True,exist_ok=True)
    labels_save_path=labels_path/'class_labels.json'
    with open(labels_save_path,'w') as f:
        json.dump({i:name for i,name in enumerate(class_names)},f,indent=2)
    print(f"Saved class Labels to {labels_path}")
except Exception as e:
    print(f"Error : {e}")


# Performance optimization: cache and prefetch in memory
try:
    AUTOTUNE=tf.data.AUTOTUNE
    train_ds=train_ds.cache().prefetch(buffer_size=AUTOTUNE)
    val_ds=val_ds.cache().prefetch(buffer_size=AUTOTUNE)
except Exception as e:
    print(f"Error : {e}")

loading_end_time=time.time()
total_loading_time=loading_end_time-loading_start_time
print(f"Total_loading_time : {total_loading_time} seconds")



# Data Augmentation Layer (Protects Against Overfitting on 49 images)
try:
    data_augmentation=tf.keras.Sequential([
        tf.keras.layers.RandomRotation(factor=0.08),
        tf.keras.layers.RandomZoom(height_factor=(-0.1,0.1)),
        tf.keras.layers.RandomTranslation(height_factor=0.05,width_factor=0.05),
        tf.keras.layers.RandomContrast(0.15)
    ],
    name='data_augmentation')

    img_height,img_width=settings.CLASSIFIER_IMG_SIZE
    input_shape=(img_height,img_width,3)
except Exception as e:
    print(f"Error : {e}")

#Model Architecture (Transfer Learning with MobileNetV3Small)

#Loading pretrained model and freezing the weights
hp=kt.HyperParameters()
class Doc_Classifier_Model(kt.HyperModel):
    def __init__(self,num_classes,model_save_path,img_size,**kwargs):
        super().__init__(**kwargs)
        self.num_classes=num_classes
        self.model_save_path=model_save_path
        self.img_size=img_size

    def build(self,hp):

        
        hp_dense_units=hp.Choice("dense_units",values=[32,64,128])
        hp_dropout=hp.Float('dropout',min_value=0.3,max_value=0.4,step=0.1)
        hp_learning_rate=hp.Choice('learning_rate',values=[1e-2,1e-3,1e-4,1e-5,1e-6,2e-2,2e-3,2e-4,2e-5,2e-6,3e-2,3e-3,3e-4,3e-5,3e-6])
        
        reg_type=hp.Choice('reg_type',['l1','l2','l1_l2','None'])
        if reg_type=='l1':
            reg=tf.keras.regularizers.L1(
                l1=hp.Float('l1',min_value=1e-5,max_value=1e-2,sampling='log')
            )
        elif reg_type=='l2':
            reg=tf.keras.regularizers.L2(
                l2=hp.Float('l2',min_value=1e-5,max_value=1e-2,sampling='log')
            )
        elif reg_type=='l1_l2':
            reg=tf.keras.regularizers.L1L2(
                l1=hp.Float('l1',min_value=1e-5,max_value=1e-2,sampling='log'),
                l2=hp.Float('l2',min_value=1e-5,max_value=1e-2,sampling='log')
            )
        else:
            reg=None


        base_model=tf.keras.applications.MobileNetV3Small(
            input_shape=input_shape,
            include_top=False,
            weights='imagenet'
        )

        base_model.trainable=False

        #constructing full model

        inputs=tf.keras.Input(shape=input_shape,name='input_image')
        x=data_augmentation(inputs)
        x=tf.keras.applications.mobilenet_v3.preprocess_input(x)
        x=base_model(x,training=False)
        x=tf.keras.layers.GlobalAveragePooling2D()(x)
        x=tf.keras.layers.BatchNormalization()(x)
        x=tf.keras.layers.Dropout(hp_dropout)(x)
        x=tf.keras.layers.Dense(hp_dense_units,activation='relu',kernel_regularizer=reg)(x)
        x=tf.keras.layers.Dropout(hp_dropout)(x)
        outputs=tf.keras.layers.Dense(num_classes,activation='softmax',name='predictions')(x)

        model=tf.keras.Model(inputs=inputs,outputs=outputs,name='mobilenetv3_doc_classifier')

        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=hp_learning_rate),
            loss=tf.keras.losses.SparseCategoricalCrossentropy(),
            metrics=['accuracy']
        )

        return model
    
    def fit(self,hp,model,x,y=None,*args,**kwargs):

        if not os.path.exists(self.model_save_path):
            self.model_save_path.mkdir(parents=True,exist_ok=True)
        
        model_checkpoint=tf.keras.callbacks.ModelCheckpoint(
            filepath=os.path.join(self.model_save_path,'best_hypermodel.keras'),
            monitor='val_accuracy',
            verbose=1,
            save_best_only=True,
            save_weights_only=False,
            mode='max',
            save_freq='epoch'
        )

        early_stopping=tf.keras.callbacks.EarlyStopping(
            monitor='val_accuracy',
            min_delta=0.005,
            patience=5,
            verbose=1,
            mode='max',
            restore_best_weights=True
        )

        reduce_lr=tf.keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.2,
            patience=3,
            min_lr=1e-6,
            verbose=1
        )
        callbacks=kwargs.pop('callbacks',[])
        callbacks.append(model_checkpoint)
        callbacks.append(early_stopping)
        callbacks.append(reduce_lr)

        return model.fit(
            x=x,
            y=None,
            epochs=20,
            callbacks=callbacks,
            verbose='auto',
            **kwargs
        )

tuner_start_time=time.time()
try:

    classifier_model=Doc_Classifier_Model(num_classes=num_classes,model_save_path=models_dir,img_size=settings.CLASSIFIER_IMG_SIZE)
    model_build=classifier_model.build(hp)
    model_build.summary()
except Exception as e:
    print(f"Error : {e}")

#HyperParameters Searching using keras_tuners BayesianOptimization
try:
    tuner_log_path=models_dir/'tuner_logs'
    if not os.path.exists(tuner_log_path):
        tuner_log_path.mkdir(parents=True,exist_ok=True)

    tuner=kt.BayesianOptimization(
        hypermodel=classifier_model,
        objective='val_accuracy',
        max_trials=15,
        executions_per_trial=1,
        directory=str(tuner_log_path),
        project_name="kyc_doc_classifier_tuning",
        seed=42,
        overwrite=True
    )

    tuner.search(
    x=train_ds,
    validation_data=val_ds
    )
except Exception as e:
    print(f"Error : {e}")

tuner_end_time=time.time()
total_tuning_time=tuner_end_time-tuner_start_time
print(f"Total Tuning time : {total_tuning_time} seconds")

#Training the Model and Saving the HyperParameters and Model Weights

training_start_time=time.time()
try:
    best_hp=tuner.get_best_hyperparameters()[0]

    best_model=tuner.hypermodel.build(best_hp)

    final_epochs=20

    print(f"Training Model for {final_epochs} epochs")

    history=classifier_model.fit(
        hp=best_hp,
        model=best_model,
        x=train_ds,
        validation_data=val_ds
    )
except Exception as e:
    print(f"Error : {e}")

training_end_time=time.time()
total_training_time=training_end_time-training_start_time
print(f"Total Training Time : {total_training_time} seconds")


try:
    weights_path=models_dir/'weights'
    if not os.path.exists(weights_path):
        weights_path.mkdir(parents=True,exist_ok=True)

    final_weights_path=weights_path/'doc_classifier.weights.h5'

    hyperparameters_path=models_dir/'hyperparameters'
    if not os.path.exists(hyperparameters_path):
        hyperparameters_path.mkdir(parents=True,exist_ok=True)
    best_hp_dict=best_hp.values
    best_hp_path=hyperparameters_path/'best_hyperparameters.json'
    with open(best_hp_path,'w') as f:
        json.dump(best_hp_dict,f,indent=4)
        print(f"Best HyperParameters Saved to : {best_hp_path}")

    best_model.save_weights(final_weights_path)
    print(f'Final weights saved successfully to : {final_weights_path}')
except Exception as e:
    print(f"Error : {e}")


try:
    print("Converting best model to TensorFlow Lite (CPU Optimized)...")
    converter=tf.lite.TFLiteConverter.from_keras_model(best_model)
    converter.optimizations=[tf.lite.Optimize.DEFAULT]
    tflite_classifier_model=converter.convert()

    lite_model_path=models_dir/'tf_model'
    if not os.path.exists(lite_model_path):
        lite_model_path.mkdir(parents=True,exist_ok=True)

    lite_model_save_path=lite_model_path/'doc_classifier.tflite'
    with open(lite_model_save_path,'wb') as f:
        f.write(tflite_classifier_model)

    size_mb=os.path.getsize(lite_model_save_path)/(1024*1024)
    print(f"Saved TFLite Model to: {lite_model_save_path} ({size_mb:.2f} MB)")
except Exception as e:
    print(f"Error : {e}")