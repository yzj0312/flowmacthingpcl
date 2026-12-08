import os
import hashlib
from torchvision import transforms
import os.path
from torch.utils.data import Dataset
import torch
from PIL import Image
import numpy as np
import pickle
import random
import math 
from tqdm import tqdm


def collate_fn(batch):
    batch = list(filter(lambda x: x is not None, batch))
    return torch.utils.data.dataloader.default_collate(batch)


def rotation_z(pts, theta):
    cos_theta = np.cos(theta)
    sin_theta = np.sin(theta)
    rotation_matrix = np.array([[cos_theta, -sin_theta, 0.0],
                                [sin_theta, cos_theta, 0.0],
                                [0.0, 0.0, 1.0]])
    return pts @ rotation_matrix.T


def rotation_y(pts, theta):
    cos_theta = np.cos(theta)
    sin_theta = np.sin(theta)
    rotation_matrix = np.array([[cos_theta, 0.0, -sin_theta],
                                [0.0, 1.0, 0.0],
                                [sin_theta, 0.0, cos_theta]])
    return pts @ rotation_matrix.T


def rotation_x(pts, theta):
    cos_theta = np.cos(theta)
    sin_theta = np.sin(theta)
    rotation_matrix = np.array([[1.0, 0.0, 0.0],
                                [0.0, cos_theta, -sin_theta],
                                [0.0, sin_theta, cos_theta]])
    return pts @ rotation_matrix.T

class ViPCDataLoader(Dataset):
    def __init__(self,filepath,data_path,status,pc_input_num=3500, view_align=False, category='all',
                 *, view_seed=None, return_sample_id=False):
        super(ViPCDataLoader,self).__init__()
        self.pc_input_num = pc_input_num
        self.status = status
        self.filelist = []
        self.cat = []
        self.key = []
        self.category = category
        self.view_align = view_align
        self.view_seed = view_seed
        self.return_sample_id = return_sample_id
        self.cat_map = {
            'plane':'02691156',
            'bench': '02828884', 
            'cabinet':'02933112', 
            'car':'02958343',
            'chair':'03001627',
            'monitor': '03211117',
            'lamp':'03636649',
            'speaker': '03691459', 
            'firearm': '04090263', 
            'couch':'04256520',
            'table':'04379243',
            'cellphone': '04401088', 
            'watercraft':'04530566'
        }
        if isinstance(filepath, (str, os.PathLike)):
            with open(filepath) as f:
                self.filelist = f.read().splitlines()
        else:
            self.filelist = list(filepath)
        
        self.imcomplete_path = os.path.join(data_path,'ShapeNetViPC-Partial')
        self.gt_path = os.path.join(data_path,'ShapeNetViPC-GT')
        self.rendering_path = os.path.join(data_path,'ShapeNetViPC-View')

        for key in self.filelist:
            if category !='all':
                if key.split('/')[0]!= self.cat_map[category]:
                    continue
            self.cat.append(key.split('/')[0])
            self.key.append(key)

        self.transform = transforms.Compose([
            transforms.Resize(224),
            transforms.ToTensor()
        ])

        print(f'{status} data num: {len(self.key)}')


    def __getitem__(self, idx):
        
        key = self.key[idx]
        category, object_id, partial_view = key.split('/')
        pc_part_path = os.path.join(self.imcomplete_path, category, object_id, partial_view + '.dat')
        if self.view_align:
            image_view = partial_view
        elif self.view_seed is not None:
            digest = hashlib.sha256(f'{self.view_seed}:{key}'.encode()).digest()
            image_view = f'{int.from_bytes(digest, "big") % 24:02d}'
        else:
            image_view = f'{random.randrange(24):02d}'
        pc_path = os.path.join(self.gt_path, category, object_id, image_view + '.dat')
        rendering = os.path.join(self.rendering_path, category, object_id, 'rendering')
        with Image.open(os.path.join(rendering, image_view + '.png')) as image:
            views = self.transform(image.convert('RGB'))
        # load partial points
        with open(pc_path,'rb') as f:
            pc = pickle.load(f).astype(np.float32)
        # load gt
        with open(pc_part_path,'rb') as f:
            pc_part = pickle.load(f).astype(np.float32)
        # incase some item point number less than 3500 
        if pc.shape[0] == 0 or pc_part.shape[0] == 0:
            raise ValueError(f'{key}: empty point cloud')
        if pc_part.shape[0]<self.pc_input_num:
            pc_part = np.repeat(pc_part,(self.pc_input_num//pc_part.shape[0])+1,axis=0)[0:self.pc_input_num]


        view_metadata = np.loadtxt(os.path.join(rendering, 'rendering_metadata.txt'))

        theta_part = math.radians(view_metadata[int(partial_view),0])
        phi_part = math.radians(view_metadata[int(partial_view),1])

        theta_img = math.radians(view_metadata[int(image_view),0])
        phi_img = math.radians(view_metadata[int(image_view),1])

        pc_part = rotation_y(rotation_x(pc_part, - phi_part),np.pi + theta_part)
        pc_part = rotation_x(rotation_y(pc_part, np.pi - theta_img), phi_img)

        # normalize partial point cloud and GT to the same scale
        gt_mean = pc.mean(axis=0) 
        pc = pc -gt_mean
        pc_L_max = np.max(np.sqrt(np.sum(abs(pc ** 2), axis=-1)))
        if not np.isfinite(pc_L_max) or pc_L_max <= 0:
            raise ValueError(f'{key}: invalid GT normalization radius')
        pc = pc/pc_L_max

        pc_part = pc_part-gt_mean
        pc_part = pc_part/pc_L_max

        sample = views.float(), torch.from_numpy(pc).float(), torch.from_numpy(pc_part).float()
        if self.return_sample_id:
            return (*sample, key)
        return sample

    def __len__(self):
        return len(self.key)


if __name__ == "__main__":
    from torch.utils.data import DataLoader
    category = "table"
    ViPCDataset = ViPCDataLoader('test_list2.txt',data_path='/home/aiello/ShapeNetViPC-Dataset',status='test', category = category)
    train_loader = DataLoader(ViPCDataset,
                              batch_size=1,
                              num_workers=1,
                              shuffle=True,
                              drop_last=True)
    
    


    for image, gt, partial in tqdm(train_loader):
        
        print(image.shape)
        
        pass
