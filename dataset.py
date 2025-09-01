import os
from math import ceil, floor
from os.path import join

import numpy as np
import torch
import trimesh
from torch.utils.data import Dataset
from trimesh.voxel import creation as vox_creation

from augment import random_permute_flat, random_permute_mlp, sorted_permute_mlp
from hd_utils import generate_mlp_from_weights, get_mlp
from siren.dataio import anime_read

import einops
import imageio
from PIL import Image
import json
import torch.nn.functional as F
import cv2
import logging
import time
import gc

# import torchvision.transforms as transforms
from torchvision.transforms.functional import to_tensor
from torchvision.transforms import (
    ToPILImage,
    Compose,
    Resize,
    CenterCrop,
    ToTensor,
    Normalize,
    Grayscale,
)

tensor_to_pil = ToPILImage()
try:
    from torchvision.transforms import InterpolationMode
    BICUBIC = InterpolationMode.BICUBIC
except ImportError:
    BICUBIC = Image.BICUBIC
from pdb import set_trace as bb
from tqdm import tqdm
from pdb import set_trace as bb

class VoxelDataset(Dataset):
    def __init__(
        self, mesh_folder, wandb_logger, model_dims, mlp_kwargs, cfg, object_names=None
    ):
        self.mesh_folder = mesh_folder
        if cfg.filter_bad:
            blacklist = set(np.genfromtxt(cfg.filter_bad_path, dtype=str))

        self.mesh_files = []
        if object_names is None:
            self.mesh_files = [
                file
                for file in list(os.listdir(mesh_folder))
                if file not in ["train_split.lst", "test_split.lst", "val_split.lst"]
            ]
        else:
            for file in list(os.listdir(mesh_folder)):
                if file.split(".")[0] in blacklist and cfg.filter_bad:
                    continue

                if (
                    ("_" in file and file.split("_")[1] in object_names)
                    or file in object_names
                    or file.split(".")[0] in object_names
                ):
                    self.mesh_files.append(file)
        self.transform = None
        self.logger = wandb_logger
        self.model_dims = model_dims
        self.cfg = cfg
        self.vox_folder = self.mesh_folder + "_vox"
        os.makedirs(self.vox_folder, exist_ok=True)

    def __getitem__(self, index):
        dir = self.mesh_files[index]
        path = join(self.mesh_folder, dir)
        resolution = self.cfg.vox_resolution
        voxel_size = 1.9 / (resolution - 1)
        total_time = self.cfg.unet_config.params.image_size
        if self.cfg.mlp_config.params.move:
            folder_name = os.path.basename(path)
            anime_file_path = os.path.join(path, folder_name + ".anime")
            nf, nv, nt, vert_data, face_data, offset_data = anime_read(anime_file_path)

            def normalize(obj, v_min, v_max):
                vertices = obj.vertices
                vertices -= np.mean(vertices, axis=0, keepdims=True)
                vertices *= 0.95 / (max(abs(v_min), abs(v_max)))
                obj.vertices = vertices
                return obj

            # total_time = min(nf, total_time)
            vert_datas = []
            v_min, v_max = float("inf"), float("-inf")

            frames = np.linspace(0, nf, total_time, dtype=int, endpoint=False)
            if self.cfg.move_sampling == "first":
                frames = np.linspace(
                    0, min(nf, total_time), total_time, dtype=int, endpoint=False
                )

            for t in frames:
                vert_data_copy = vert_data
                if t > 0:
                    vert_data_copy = vert_data + offset_data[t - 1]
                vert_datas.append(vert_data_copy)
                vert = vert_data_copy - np.mean(vert_data_copy, axis=0, keepdims=True)
                v_min = min(v_min, np.amin(vert))
                v_max = max(v_max, np.amax(vert))
            grids = []
            for vert_data in vert_datas:
                obj = trimesh.Trimesh(vert_data, face_data)
                obj = normalize(obj, v_min, v_max)
                voxel_grid: trimesh.voxel.VoxelGrid = vox_creation.voxelize(
                    obj, pitch=voxel_size
                )
                voxel_grid.fill()
                grid = voxel_grid.matrix
                padding_amounts = [
                    (floor((resolution - length) / 2), ceil((resolution - length) / 2))
                    for length in grid.shape
                ]
                grid = np.pad(grid, padding_amounts).astype(np.float32)
                grids.append(grid)
            grid = np.stack(grids)
        else:
            mesh: trimesh.Trimesh = trimesh.load(path)
            coords = np.asarray(mesh.vertices)
            coords = coords - np.mean(coords, axis=0, keepdims=True)
            v_max = np.amax(coords)
            v_min = np.amin(coords)
            coords *= 0.95 / (max(abs(v_min), abs(v_max)))
            mesh.vertices = coords
            voxel_grid: trimesh.voxel.VoxelGrid = vox_creation.voxelize(
                mesh, pitch=voxel_size
            )
            voxel_grid.fill()
            grid = voxel_grid.matrix
            padding_amounts = [
                (floor((resolution - length) / 2), ceil((resolution - length) / 2))
                for length in grid.shape
            ]
            grid = np.pad(grid, padding_amounts).astype(np.float32)

        # Convert 0 regions to -1, so that the input is -1 or +1.
        grid[grid == 0] = -1

        grid = torch.tensor(grid).float()

        # Doing some sanity checks for 4D and 3D generations
        if self.cfg.mlp_config.params.move:
            assert (
                grid.shape[0] == total_time
                and grid.shape[1] == resolution
                and grid.shape[2] == resolution
                and grid.shape[3] == resolution
            )
            return grid, 0
        else:
            assert (
                grid.shape[0] == resolution
                and grid.shape[1] == resolution
                and grid.shape[2] == resolution
            )

        return grid[None, ...], 0

    def __len__(self):
        return len(self.mesh_files)


class WeightDataset(Dataset):
    def __init__(
        self, mlps_folder, wandb_logger, model_dims, mlp_kwargs, cfg, object_names=None
    ):
        self.mlps_folder = mlps_folder
        self.condition = cfg.transformer_config.params.condition
        files_list = list(os.listdir(mlps_folder))
        blacklist = {}
        if cfg.filter_bad:
            blacklist = set(np.genfromtxt(cfg.filter_bad_path, dtype=str))
        if object_names is None:
            self.mlp_files = [file for file in list(os.listdir(mlps_folder))]
        else:
            self.mlp_files = []
            for file in list(os.listdir(mlps_folder)):
                # Excluding black listed shapes
                if cfg.filter_bad and file.split("_")[1] in blacklist:
                    continue
                # Check if file is in corresponding split (train, test, val)
                # In fact, only train split is important here because we don't use test or val MLP weights
                if ("_" in file and (file.split("_")[1] in object_names or (
                        file.split("_")[1] + "_" + file.split("_")[2]) in object_names)) or (file in object_names):
                    self.mlp_files.append(file)
        self.transform = None
        self.logger = wandb_logger
        self.model_dims = model_dims
        self.mlp_kwargs = mlp_kwargs
        if cfg.augment in ["permute", "permute_same", "sort_permute"]:
            self.example_mlp = get_mlp(mlp_kwargs)
        self.cfg = cfg
        if "first_weight_name" in cfg and cfg.first_weight_name is not None:
            self.first_weights = self.get_weights(
                torch.load(os.path.join(self.mlps_folder, cfg.first_weight_name))
            ).float()
        else:
            self.first_weights = torch.tensor([0])

    def get_weights(self, state_dict):
        weights = []
        shapes = []
        for weight in state_dict:
            shapes.append(np.prod(state_dict[weight].shape))
            weights.append(state_dict[weight].flatten().cpu())
        weights = torch.hstack(weights)
        prev_weights = weights.clone()

        # Some augmentation methods are available althougwe don't use them in the main paper
        if self.cfg.augment == "permute":
            weights = random_permute_flat(
                [weights], self.example_mlp, None, random_permute_mlp
            )[0]
        if self.cfg.augment == "sort_permute":
            example_mlp = generate_mlp_from_weights(weights, self.mlp_kwargs)
            weights = random_permute_flat(
                [weights], example_mlp, None, sorted_permute_mlp
            )[0]
        if self.cfg.augment == "permute_same":
            weights = random_permute_flat(
                [weights],
                self.example_mlp,
                int(np.random.random() * self.cfg.augment_amount),
                random_permute_mlp,
            )[0]
        if self.cfg.jitter_augment:
            weights += np.random.uniform(0, 1e-3, size=weights.shape)

        if self.transform:
            weights = self.transform(weights)
        # We also return prev_weights, in case you want to do permutation, we store prev_weights to sanity check later
        return weights, prev_weights

    def __getitem__(self, index):
        file = self.mlp_files[index]
        dir = join(self.mlps_folder, file)
        if os.path.isdir(dir):
            path1 = join(dir, "checkpoints", "model_final.pth")
            path2 = join(dir, "checkpoints", "model_current.pth")
            state_dict = torch.load(path1 if os.path.exists(path1) else path2)
        else:
            state_dict = torch.load(dir, map_location=torch.device("cpu"))

        weights, weights_prev = self.get_weights(state_dict)

        if self.cfg.augment == "inter":
            other_index = np.random.choice(len(self.mlp_files))
            other_dir = join(self.mlps_folder, self.mlp_files[other_index])
            other_state_dict = torch.load(other_dir)
            other_weights, _ = self.get_weights(other_state_dict)
            lerp_alpha = np.random.uniform(
                low=0, high=self.cfg.augment_amount
            )  # Prev: 0.3
            weights = torch.lerp(weights, other_weights, lerp_alpha)

        return weights.float(), weights_prev.float(), weights_prev.float()

    def __len__(self):
        return len(self.mlp_files)

trans_t = lambda t: torch.Tensor(
    [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, t], [0, 0, 0, 1]]
).float()

rot_phi = lambda phi: torch.Tensor(
    [
        [1, 0, 0, 0],
        [0, torch.cos(phi), -torch.sin(phi), 0],
        [0, torch.sin(phi), torch.cos(phi), 0],
        [0, 0, 0, 1],
    ]
).float()

rot_theta = lambda th: torch.Tensor(
    [
        [torch.cos(th), 0, -torch.sin(th), 0],
        [0, 1, 0, 0],
        [torch.sin(th), 0, torch.cos(th), 0],
        [0, 0, 0, 1],
    ]
).float()


def pose_spherical(theta, phi, radius):
    c2w = trans_t(radius)
    c2w = rot_phi(phi / 180.0 * torch.pi) @ c2w
    c2w = rot_theta(theta / 180.0 * torch.pi) @ c2w
    c2w = (
        torch.tensor([[-1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]]).float()
        @ c2w
    )
    return c2w


class NeRFInstDataset(torch.utils.data.Dataset):

    def __init__(
        self,
        basedir,
        half_res=False,
        target_split="train",
        white_bkgd=True,
        num_cond=5,
        cond_split="train",
        cfg=None
    ):
        super().__init__()
        self.metas = {}
        self.uid = os.path.basename(basedir)
        self.metadir = os.path.join(basedir)
        with open(os.path.join(self.metadir, f"transforms_{cond_split}.json"), "r") as fp:
            self.cond_meta = json.load(fp)
        with open(
            os.path.join(self.metadir, "transforms_{}.json".format(target_split)), "r"
        ) as fp:
            self.target_meta = json.load(fp)

        self.ori_num_cond = num_cond
        self.target_split = target_split
        self.cond_split = cond_split
        self.cfg = cfg
        len_cond = len(self.cond_meta["frames"])
        len_target = len(self.target_meta["frames"])

        cond_idx = np.arange(len_cond)
        target_idx = np.arange(len_target)

        self.target_meta["frames"] = [self.target_meta["frames"][i] for i in target_idx]
        self.cond_meta["frames"] = [self.cond_meta["frames"][i] for i in cond_idx]

        self.half_res = half_res
        self.white_bkgd = white_bkgd
        self.cond_basedir = os.path.join(basedir, cond_split)
        self.target_basedir = os.path.join(basedir, target_split)

        tmp_img = os.path.join(
            self.target_basedir, self.cond_meta["frames"][0]["file_path"].split('/')[-1] + '.png'
        )
        tmp_img = np.array(imageio.imread(tmp_img))
        self.H, self.W = tmp_img.shape[:2]
        if 'focal' in self.cond_meta:
            self.focal = self.cond_meta["focal"]
        else:
            self.focal = 0.5 * self.W / np.tan(0.5 * float(self.cond_meta["camera_angle_x"]))
        if self.half_res:
            # self.H = self.H // 4
            # self.W = self.W // 4
            # self.focal = self.focal / 4.0
            self.H = self.H // 2
            self.W = self.W // 2
            self.focal = self.focal / 2.0

            # self.focal = self.focal * 320 / self.H
            # self.H = 320
            # self.W = 320

    def load_img_pose(self, frame, basedir):
        fname = os.path.join(basedir, frame["file_path"].split('/')[-1] + '.png')
        # bb()
        img = Image.open(fname)
        mask = img.getchannel(3)
        if self.half_res:
            img = img.resize((self.W, self.H), Image.LANCZOS)
            mask = mask.resize((self.W, self.H), Image.NEAREST)

        img = einops.rearrange(to_tensor(img), "c h w -> h w c")
        mask = to_tensor(mask)

        if self.white_bkgd:
            img = img[..., :3] * img[..., -1:] + (1.0 - img[..., -1:])

        pose = torch.Tensor(frame["transform_matrix"]).float()

        return img, pose, mask

    def preprocess_cond_img_for_embedding(self, image):
        reso = 224
        img_pil = tensor_to_pil(einops.rearrange(image, "h w c -> c h w"))

        # for clip.
        def _convert_image_to_rgb(image):
            return image.convert("RGB")

        tf_clip = Compose(
            [
                Resize(reso, interpolation=BICUBIC),
                CenterCrop(reso),
                _convert_image_to_rgb,
                ToTensor(),
                Normalize(
                    (0.48145466, 0.4578275, 0.40821073),
                    (0.26862954, 0.26130258, 0.27577711),
                ),
            ]
        )
        img_for_clip = tf_clip(img_pil)
        # for sp.
        tf_sp = Compose([Resize((reso, reso)), Grayscale(), ToTensor()])
        img_for_sp = tf_sp(img_pil)
        return img_for_clip, img_for_sp

    def preprocess_cond_img_for_sdvae(self, image):
        reso = 256
        assert (image.shape[0] == image.shape[1]) and (image.shape[2] == 3)
        image = ((image - 0.5) * 2).permute(2, 0, 1)  # h w c -> c h w
        if image.shape[1] != reso:
            image = F.interpolate(
                image.unsqueeze(0),
                size=(reso, reso),
                mode="bilinear",
                align_corners=False,
            )[0]
        return image

    def __getitem__(self, idx):
        cond_idx = idx // len(self.target_meta["frames"])
        res1 = self.get_cond_target(cond_idx)
        return res1

    def get_weights(self, state_dict):
        weights = []
        shapes = []
        for weight in state_dict:
            shapes.append(np.prod(state_dict[weight].shape))
            weights.append(state_dict[weight].flatten().cpu())
        weights = torch.hstack(weights)
        prev_weights = weights.clone()

        # Some augmentation methods are available althougwe don't use them in the main paper
        if self.cfg.augment == "permute":
            weights = random_permute_flat(
                [weights], self.example_mlp, None, random_permute_mlp
            )[0]
        if self.cfg.augment == "sort_permute":
            example_mlp = generate_mlp_from_weights(weights, self.mlp_kwargs)
            weights = random_permute_flat(
                [weights], example_mlp, None, sorted_permute_mlp
            )[0]
        if self.cfg.augment == "permute_same":
            weights = random_permute_flat(
                [weights],
                self.example_mlp,
                int(np.random.random() * self.cfg.augment_amount),
                random_permute_mlp,
            )[0]
        if self.cfg.jitter_augment:
            weights += np.random.uniform(0, 1e-3, size=weights.shape)

        # We also return prev_weights, in case you want to do permutation, we store prev_weights to sanity check later
        return weights, prev_weights

    def get_cond_target(self, cond_idx, num_cond=6, num_target=6):
        if not(self.target_split == 'val' and self.cond_split == 'val'):
            mlp_weights_path = os.path.join(self.metadir, 'nerf_weights_pytorch.pth')
            ngp_mlp_weights = torch.load(mlp_weights_path)
            weights, weights_prev = self.get_weights(ngp_mlp_weights)

            grid_weights_path = os.path.join(self.metadir, 'grid.pth')
            grid_weights = grid_weights_path


        len_cond = len(self.cond_meta["frames"])
        len_target = len(self.target_meta["frames"])
        cond_indices = np.random.choice(len_cond, size=num_cond, replace=False)
        target_indices = np.random.choice(len_target, size=num_target, replace=False)
        frame_cond = [self.cond_meta["frames"][i] for i in cond_indices]
        frame_target = [self.target_meta["frames"][i] for i in target_indices]

        conds = [self.load_img_pose(frame, self.cond_basedir) for frame in frame_cond]
        targets = [self.load_img_pose(frame, self.target_basedir) for frame in frame_target]

        img_cond = torch.stack([cond[0] for cond in conds])
        pose_cond = torch.stack([cond[1] for cond in conds])
        mask_cond = torch.stack([cond[2] for cond in conds])
        img_target = torch.stack([target[0] for target in targets])
        pose_target = torch.stack([target[1] for target in targets])
        mask_target = torch.stack([target[2] for target in targets])

        rot_cond = pose_cond.clone()
        rot_cond[..., :3, -1] = 0
        assert (rot_cond.det().abs() > 1e-5).all(), f'singluar matrix: {rot_cond.det()}'
        pose_rel = pose_target

        # print(
        #     type(img_cond),
        #     type(pose_cond),
        #     type(mask_cond),
        #     type(img_target),
        #     type(pose_target),
        #     type(mask_target),
        #     type(cond_indices),
        #     type(target_indices),
        #     type(self.uid),
        # )
        # exit(0)
        if self.target_split == 'val' and self.cond_split == 'val':
            return {
                "cond_img": img_cond,
                "target_img": img_target,
                "target_pose": pose_rel,
                "cond_pose": pose_cond,
                "mask_cond": mask_cond,
                "mask_target": mask_target,
                "cond_indices": cond_indices,
                "target_indices": target_indices,
                "uid": self.uid,
            }
        else:
            return {
                "cond_img": img_cond,
                "target_img": img_target,
                "target_pose": pose_rel,
                "cond_pose": pose_cond,
                "mask_cond": mask_cond,
                "mask_target": mask_target,
                "cond_indices": cond_indices,
                "target_indices": target_indices,
                "uid": self.uid,
                "ngp_mlp_weights": ngp_mlp_weights,
                "weights": weights,
                "weights_prev": weights_prev,
                "grid_weights": grid_weights,
            }

    def __len__(self):
        if self.target_split == "train":
            return len(self.cond_meta["frames"])
        else:
            return 1


class NeRFsDataset(torch.utils.data.Dataset):

    def __init__(
        self,
        json_file,
        half_res=False,
        target_split="train",
        white_bkgd=True,
        num_cond=5,
        cond_split="train",
        cfg=None
    ):
        super().__init__()

        print("collecting object directories...")
        with open(json_file, 'r') as f:
            data = json.load(f)
        self.obj_dirs = data

        logging.info(f"Found {len(self.obj_dirs)} objects")
        # n_val_samples = 100 if len(self.obj_dirs) > 100 else len(self.obj_dirs)
        self.half_res = half_res
        self.white_bkgd = white_bkgd
        self.target_split = target_split
        self.num_cond = num_cond
        self.cond_split = cond_split
        self.cfg = cfg
        print("filtering and initializing object instance datasets...")
        print(f"loading first object from dir {self.obj_dirs[0]}")
        self.dataset_sample = self.prepare_single_obj_dataset(self.obj_dirs[0])
        print(f"there are {len(self.obj_dirs)} objects in {target_split} set.")

        self.H = self.dataset_sample.H
        self.W = self.dataset_sample.W
        self.focal = self.dataset_sample.focal
        self.len_cond = self.dataset_sample.ori_num_cond
        self.len_target = len(self.dataset_sample.target_meta["frames"])
        self.len_sample = len(self.dataset_sample)

    def prepare_single_obj_dataset(self, obj_dir):
        metadir = os.path.join(obj_dir)
        # tf_path = os.path.join(metadir, "transform_train.json")
        if os.path.isdir(metadir):
            return NeRFInstDataset(
                obj_dir,
                half_res=self.half_res,
                target_split='train',
                white_bkgd=self.white_bkgd,
                num_cond=self.num_cond,
                cond_split='train',
                cfg=self.cfg
            )
        return None

    def __len__(self):
        # if self.target_split == "train":
        #     return int(1e9)
        return self.len_sample * len(self.obj_dirs)

    def __getitem__(self, idx):
        if not hasattr(self, 'last_gc') or time.time() - self.last_gc > 30:
            gc.collect()
            self.last_gc = time.time()
        try:
            if self.target_split == "train":
                idx = idx % (self.len_sample * len(self.obj_dirs))
            ds_idx = idx // self.len_sample
            obj_dataset = self.prepare_single_obj_dataset(self.obj_dirs[ds_idx])
            obj_idx = (idx % self.len_sample) % len(obj_dataset)
            res = obj_dataset[obj_idx]
            res["cond_indices"] += ds_idx * self.len_cond
            res["target_indices"] += ds_idx * self.len_target
            res["obj_id"] = os.path.basename(self.obj_dirs[ds_idx])
            res["obj_dir"] = self.obj_dirs[ds_idx]
            return res
        except Exception as e:
            print(f"Error at index {idx}: {e}")
            return self.__getitem__((idx + 1) % len(self))
