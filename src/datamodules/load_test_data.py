import numpy as np

def load_cifar_corruption(corrupt_no, serverity_level, show_corruption=None):
    corrupt_list = ['brightness', 'contrast', 'defocus_blur', 'elastic_transform', 'fog', 
                    'frost', 'gaussian_blur', 'gaussian_noise', 'glass_blur', 'impulse_noise',
                    'jpeg_compression', 'motion_blur', 'pixelate', 'saturate', 'shot_noise',
                    'snow', 'spatter', 'speckle_noise', 'zoom_blur']
    
    full_path = '/staging/leuven/stg_00155/ood_datasets/CIFAR10_C/'
    labels = np.load(full_path + 'labels.npy', allow_pickle=True)
    inputs = np.load(full_path + corrupt_list[corrupt_no] + '.npy', allow_pickle=True)
    
    s = serverity_level
    if s in [1, 2, 3, 4, 5]:
        start_index = (s - 1) * 10000
        x = inputs[start_index:start_index + 10000] if s != 5 else inputs[start_index:]
        y = labels[start_index:start_index + 10000] if s != 5 else labels[start_index:]
    else:
        raise ValueError("Invalid value of Serverity Level")
    # y = to_categorical(y, 10)
    y = np.eye(10)[y]
    if show_corruption:
        print('Corruption Type: ', corrupt_list[corrupt_no])
    
    x = x / 255.0
    x = x.astype('float32')
    
    # val_samples = -100
    
    # x = x[val_samples:]
    # y = y[val_samples:]
    return x, y
