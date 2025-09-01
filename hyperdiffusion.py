import copy
import os

import numpy as np
import pytorch_lightning as pl
import torch
import trimesh
from pytorch_lightning.utilities.types import EPOCH_OUTPUT
from scipy.spatial.transform import Rotation
from tqdm import tqdm

import wandb
from diffusion.gaussian_diffusion import (GaussianDiffusion, LossType,
                                          ModelMeanType, ModelVarType)
from evaluation_metrics_3d import compute_all_metrics, compute_all_metrics_4d
from hd_utils import (Config, calculate_fid_3d, generate_mlp_from_weights,
                      render_mesh, render_meshes)
from siren import sdf_meshing
from siren.dataio import anime_read
from siren.experiment_scripts.test_sdf import SDFDecoder
from encoder.dino_wrapper import DinoWrapper
import einops
from pdb import set_trace as bb
from torch import nn


class TokenCompressor(nn.Module): 
    def __init__(self): 
        super().__init__() 
        self.conv = nn.Conv1d( in_channels=128, # 特征维度 
        out_channels=128, # 保持不变 
        kernel_size=17, # 卷积核大小（可以调） 
        stride=18, # 步长，约等于 1182/64 
        padding=0 
    ) 

    def forward(self, x):
        # x: [B, 1182, 128] 
        x = x.transpose(1, 2) # → [B, 128, 1182] 
        x = self.conv(x) # → [B, 128, ~64] 
        x = x.transpose(1, 2) # → [B, 64, 128] 
        return x
class HyperDiffusion(pl.LightningModule):
    def __init__(
        self, model, train_dt, val_dt, test_dt, mlp_kwargs, image_shape, method, cfg
    ):
        super().__init__()
        self.model = model
        self.cfg = cfg
        self.method = method
        self.mlp_kwargs = mlp_kwargs
        self.val_dt = val_dt
        self.train_dt = train_dt
        self.test_dt = test_dt
        self.ae_model = None
        self.sample_count = min(
            8, Config.get("batch_size")
        )  # it shouldn't be more than 36 limited by batch_size
        fake_data = torch.randn(*image_shape)

        encoded_outs = fake_data
        print("encoded_outs.shape", encoded_outs.shape)
        timesteps = Config.config["timesteps"]
        betas = torch.tensor(np.linspace(1e-4, 2e-2, timesteps))
        self.image_size = encoded_outs[:1].shape

        # Initialize diffusion utiities
        self.diff = GaussianDiffusion(
            betas=betas,
            model_mean_type=ModelMeanType[cfg.diff_config.params.model_mean_type],
            model_var_type=ModelVarType[cfg.diff_config.params.model_var_type],
            loss_type=LossType[cfg.diff_config.params.loss_type],
            diff_pl_module=self,
        )
        self.encoder = DinoWrapper("facebook/dino-vitb16", freeze=False)
        self.mlp1 = nn.Sequential(
            nn.Linear(768, 512),
            nn.SiLU(),
            nn.Linear(512, 128)
        )
        self.conv_64 = TokenCompressor()
        self.mlp2 = nn.Sequential(
            nn.Linear(18944, 18689)  # Directly map from 18944 to 18689
        )

    def forward(self, images, cond_embedding):
        t = (
            torch.randint(0, high=self.diff.num_timesteps, size=(images.shape[0],))
            .long()
            .to(self.device)
        )

        images = images * self.cfg.normalization_factor
        x_t, e = self.diff.q_sample(images, t, cond_embedding)
        x_t = x_t.float()
        e = e.float()
        return self.model(x_t, t, cond_embedding), e

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(self.parameters(), lr=Config.get("lr"))
        if self.cfg.scheduler:
            scheduler = {
                "scheduler": torch.optim.lr_scheduler.StepLR(
                    optimizer, step_size=self.cfg.scheduler_step, gamma=0.9
                ),  
            }
            return [optimizer], [scheduler]
        return optimizer

    def grid_to_mesh(self, grid):
        grid = np.where(grid > 0, True, False)
        vox_grid = trimesh.voxel.VoxelGrid(grid)
        try:
            vox_grid = vox_grid.marching_cubes
        except:
            return vox_grid.as_boxes()
        vert = vox_grid.vertices
        if len(vert) == 0:
            return vox_grid
        vert /= grid.shape[-1]
        vert = 2 * vert - 1
        vox_grid.vertices = vert
        return vox_grid

    def encode(self, img, pose):
        B, N, H, W, C = img.shape
        img = einops.rearrange(img, "B N H W C -> B N C H W")
        pose = einops.rearrange(pose, "B N H W -> B N (H W)")
        feat = self.encoder(img, pose)
        feat = einops.rearrange(feat, "(B N) L D -> B (N L) D", B=B, N=N)
        return feat

    def training_step(self, train_batch, batch_idx):
        # Extract input_data (either voxel or weight) which is the first element of the tuple
        bb()
        input_data = train_batch['weights']
        cond_img = train_batch["cond_img"]
        cond_pose = train_batch["cond_pose"]
        cond_embedding = self.encode(cond_img, cond_pose)
        cond_embedding = self.mlp1(cond_embedding)
        cond_embedding = self.conv_64(cond_embedding)
        cond_embedding = cond_embedding.reshape(cond_embedding.shape[0], -1)

        # At the first step output first element in the dataset as a sanit check
        if "hyper" in self.method and self.trainer.global_step == 0:
            curr_weights = Config.get("curr_weights")
            img = input_data[0].flatten()[:curr_weights]
            print(img.shape)
            mlp = generate_mlp_from_weights(img, self.mlp_kwargs).cuda()

            print("Input images shape:", input_data.shape)
        elif self.method == "raw_3d" and self.trainer.global_step == 0:
            if self.cfg.mlp_config.params.move:
                out_imgs = []
                rot_matrix = Rotation.from_euler("zyx", [45, 180, 90], degrees=True)

                for voxel in input_data[0]:
                    grid = voxel.cpu().numpy()
                    vox_grid_mesh = self.grid_to_mesh(grid)
                    vox_grid_mesh.vertices = (
                        rot_matrix.apply(vox_grid_mesh.vertices) * 0.9
                    )
                    img, _ = render_mesh(vox_grid_mesh)
                    out_imgs.append(img)
                self.logger.experiment.log(
                    {
                        f"first_voxel_move": wandb.Video(
                            np.transpose(np.array(out_imgs), axes=(0, 3, 1, 2)), fps=12
                        )
                    }
                )
            else:
                grid = np.array(input_data[0, 0].cpu())
                vox_grid_mesh = self.grid_to_mesh(grid)
                img, _ = render_mesh(vox_grid_mesh)
                self.logger.log_image("first_voxel", [img])

        # Output statistics every 100 step
        if self.trainer.global_step % 100 == 0:
            print(input_data.shape)
            print(
                "Orig weights[0].stats",
                input_data.min().item(),
                input_data.max().item(),
                input_data.mean().item(),
                input_data.std().item(),
            )

        # Sample a diffusion timestep
        t = (
            torch.randint(0, high=self.diff.num_timesteps, size=(input_data.shape[0],))
            .long()
            .to(self.device)
        )

        # Execute a diffusion forward pass
        loss_terms = self.diff.training_losses(
            self.model,
            input_data * self.cfg.normalization_factor,
            t,
            cond_embedding,
            self.mlp_kwargs,
            self.logger,
            model_kwargs=None,
        )
        loss_mse = loss_terms["loss"].mean()
        self.log("train_loss", loss_mse)

        loss = loss_mse
        return loss

    def validation_step(self, val_batch, batch_idx):
        input_data = val_batch['weights']
        cond_img = val_batch["cond_img"]
        cond_pose = val_batch["cond_pose"]
        cond_embedding = self.encode(cond_img, cond_pose)
        cond_embedding = self.mlp1(cond_embedding)
        cond_embedding = self.conv_64(cond_embedding)
        cond_embedding = cond_embedding.reshape(cond_embedding.shape[0], -1)

        metric_fn = (
            self.calc_metrics_4d
            if self.cfg.mlp_config.params.move
            else self.calc_metrics
        )
        metrics = metric_fn("train", cond_embedding)
        for metric_name in metrics:
            self.log("train/" + metric_name, metrics[metric_name])
        metrics = metric_fn("val", cond_embedding)
        for metric_name in metrics:
            self.log("val/" + metric_name, metrics[metric_name])

    # def training_epoch_end(self, outputs: EPOCH_OUTPUT) -> None:
    #     epoch_loss = sum(output["loss"] for output in outputs) / len(outputs)
    #     self.log("epoch_loss", epoch_loss)

    #     # Handle 3D/4D sample generation
    #     if self.method == "hyper_3d":
    #         if self.current_epoch % 10 == 0:
    #             x_0s = (
    #                 self.diff.ddim_sample_loop(self.model, (4, *self.image_size[1:]))
    #                 .cpu()
    #                 .float()
    #             )
    #             x_0s = x_0s / self.cfg.normalization_factor
    #             print(
    #                 "x_0s[0].stats",
    #                 x_0s.min().item(),
    #                 x_0s.max().item(),
    #                 x_0s.mean().item(),
    #                 x_0s.std().item(),
    #             )
    #             if self.mlp_kwargs.move:
    #                 for i, x_0 in enumerate(x_0s):
    #                     out_imgs = []
    #                     mesh_frames, _ = self.generate_meshes(
    #                         x_0.unsqueeze(0), None, res=256
    #                     )
    #                     for mesh in mesh_frames:
    #                         rot_matrix = Rotation.from_euler(
    #                             "zyx", [45, 180, 90], degrees=True
    #                         )
    #                         mesh.vertices = rot_matrix.apply(mesh.vertices)
    #                         img, _ = render_mesh(mesh)

    #                         out_imgs.append(img)
    #                     self.logger.experiment.log(
    #                         {
    #                             f"generated_renders_{i}": wandb.Video(
    #                                 np.transpose(np.array(out_imgs), axes=(0, 3, 1, 2)),
    #                                 fps=12,
    #                             )
    #                         }
    #                     )
    #             else:
    #                 meshes, sdfs = self.generate_meshes(x_0s, None, res=512)
    #                 for mesh in meshes:
    #                     mesh.vertices *= 2
    #                 print(
    #                     "sdfs.stats",
    #                     sdfs.min().item(),
    #                     sdfs.max().item(),
    #                     sdfs.mean().item(),
    #                     sdfs.std().item(),
    #                 )
    #                 out_imgs = render_meshes(meshes)
    #                 self.logger.log_image(
    #                     "generated_renders", out_imgs, step=self.current_epoch
    #                 )
    #     # Handle Voxel baseline sample generation
    #     elif self.method == "raw_3d":
    #         if self.current_epoch % 5 == 0:
    #             x_0s = (
    #                 self.diff.ddim_sample_loop(
    #                     self.model, (self.cfg.batch_size, *self.image_size[1:])
    #                 )
    #                 .cpu()
    #                 .float()
    #             )
    #             print(
    #                 "x_0s[0].stats",
    #                 x_0s.min().item(),
    #                 x_0s.max().item(),
    #                 x_0s.mean().item(),
    #                 x_0s.std().item(),
    #             )
    #             if self.cfg.mlp_config.params.move:
    #                 rot_matrix = Rotation.from_euler("zyx", [45, 180, 90], degrees=True)
    #                 for i, voxel_frames in enumerate(x_0s):
    #                     out_imgs = []
    #                     for voxel in voxel_frames[0]:
    #                         grid = voxel.cpu().numpy()
    #                         vox_grid_mesh = self.grid_to_mesh(grid)
    #                         vox_grid_mesh.vertices = (
    #                             rot_matrix.apply(vox_grid_mesh.vertices) * 0.9
    #                         )
    #                         img, _ = render_mesh(vox_grid_mesh)
    #                         out_imgs.append(img)
    #                     self.logger.experiment.log(
    #                         {
    #                             f"generated_render_videos_{i}": wandb.Video(
    #                                 np.transpose(np.array(out_imgs), axes=(0, 3, 1, 2)),
    #                                 fps=12,
    #                             )
    #                         }
    #                     )
    #             else:
    #                 imgs = []
    #                 for vox_grid in x_0s:
    #                     vox_grid_mesh = self.grid_to_mesh(vox_grid[0])
    #                     img, _ = render_mesh(vox_grid_mesh)
    #                     imgs.append(img)
    #                 self.logger.log_image(
    #                     "generated_renders", imgs, step=self.current_epoch
    #                 )

    def generate_meshes(self, x_0s, folder_name="meshes", info="0", res=64, level=0):
        x_0s = x_0s.view(len(x_0s), -1)
        curr_weights = Config.get("curr_weights")
        x_0s = x_0s[:, :curr_weights]
        meshes = []
        sdfs = []
        for i, weights in enumerate(x_0s):
            mlp = generate_mlp_from_weights(weights, self.mlp_kwargs)
            sdf_decoder = SDFDecoder(
                self.mlp_kwargs.model_type,
                None,
                "nerf" if self.mlp_kwargs.model_type == "nerf" else "mlp",
                self.mlp_kwargs,
            )
            sdf_decoder.model = mlp.cuda().eval()
            with torch.no_grad():
                effective_file_name = (
                    f"{folder_name}/mesh_epoch_{self.current_epoch}_{i}_{info}"
                    if folder_name is not None
                    else None
                )
                if self.mlp_kwargs.move:
                    for i in range(16):
                        v, f, sdf = sdf_meshing.create_mesh(
                            sdf_decoder,
                            effective_file_name,
                            N=res,
                            level=0
                            if self.mlp_kwargs.output_type in ["occ", "logits"]
                            else 0,
                            time_val=i,
                        )  # 0.9
                        if (
                            "occ" in self.mlp_kwargs.output_type
                            or "logits" in self.mlp_kwargs.output_type
                        ):
                            tmp = copy.deepcopy(f[:, 1])
                            f[:, 1] = f[:, 2]
                            f[:, 2] = tmp
                        sdfs.append(sdf)
                        mesh = trimesh.Trimesh(v, f)
                        meshes.append(mesh)
                else:
                    v, f, sdf = sdf_meshing.create_mesh(
                        sdf_decoder,
                        effective_file_name,
                        N=res,
                        level=level
                        if self.mlp_kwargs.output_type in ["occ", "logits"]
                        else 0,
                    )
                    if (
                        "occ" in self.mlp_kwargs.output_type
                        or "logits" in self.mlp_kwargs.output_type
                    ):
                        tmp = copy.deepcopy(f[:, 1])
                        f[:, 1] = f[:, 2]
                        f[:, 2] = tmp
                    sdfs.append(sdf)
                    mesh = trimesh.Trimesh(v, f)
                    meshes.append(mesh)
        sdfs = torch.stack(sdfs)
        return meshes, sdfs

    def print_summary(self, flat, func):
        var = func(flat, dim=0)
        print(
            var.shape,
            var.mean().item(),
            var.std().item(),
            var.min().item(),
            var.max().item(),
        )
        print(var.shape, func(flat))

    def calc_metrics_4d(self, split_type):
        dataset_path = os.path.join(
            Config.config["dataset_dir"], Config.config["dataset"]
        )
        n_points = self.cfg.val.num_points
        test_object_names = np.genfromtxt(
            os.path.join(dataset_path, f"{split_type}_split.lst"), dtype="str"
        )
        print(f"{split_type}_object_names.length", len(test_object_names))
        if split_type == "val" and self.cfg.val.num_samples is not None:
            test_object_names = test_object_names[: self.cfg.val.num_samples]
        elif split_type == "train" and self.cfg.val.num_samples is not None:
            test_object_names = test_object_names[: self.cfg.val.num_samples]

        # This parameter is for 4D
        total_time = (
            16
            if self.cfg.method == "hyper_3d"
            else self.cfg.unet_config.params.image_size
        )

        ref_pcs = []
        sample_pcs = []

        def normalize_vertices(vertices, v_min, v_max):
            vertices -= np.mean(vertices, axis=0, keepdims=True)
            vertices *= 0.95 / (max(abs(v_min), abs(v_max)))
            return vertices

        for file in test_object_names:
            pc_per_anim = []
            seq_path = os.path.join(dataset_path, file, file + ".anime")
            nf, nv, nt, vert_data, face_data, offset_data = anime_read(seq_path)

            v_min, v_max = float("inf"), float("-inf")
            pcs = []
            for t in np.linspace(0, nf, total_time, dtype=int, endpoint=False):
                vert_data_copy = vert_data
                if t > 0:
                    vert_data_copy = vert_data + offset_data[t - 1]
                obj = trimesh.Trimesh(vert_data_copy, face_data)
                pc = obj.sample(n_points)
                pcs.append(pc)
                pc_zero_cent = pc - np.mean(pc, axis=0, keepdims=True)
                v_min = min(v_min, np.amin(pc_zero_cent))
                v_max = max(v_max, np.amax(pc_zero_cent))
            for i, pc in enumerate(pcs):
                pc = normalize_vertices(pc, v_min, v_max)
                pc_per_anim.append(pc)
            ref_pcs.append(pc_per_anim)
        ref_pcs = np.array(ref_pcs)

        num_mesh_to_generates = len(ref_pcs)
        sample_x_0s = []
        test_batch_size = (
            100 if self.cfg.method == "hyper_3d" else self.cfg.batch_size + 1
        )
        for _ in tqdm(range(num_mesh_to_generates // test_batch_size)):
            sample_x_0s.append(
                self.diff.ddim_sample_loop(
                    self.model, (test_batch_size, *self.image_size[1:])
                )
            )

        if num_mesh_to_generates % test_batch_size != 0:
            sample_x_0s.append(
                self.diff.ddim_sample_loop(
                    self.model,
                    (num_mesh_to_generates % test_batch_size, *self.image_size[1:]),
                )
            )

        sample_x_0s = torch.vstack(sample_x_0s)
        print("Sampled")

        for i, x_0 in enumerate(tqdm(sample_x_0s)):
            v_min, v_max = float("inf"), float("-inf")
            if "hyper" in self.cfg.method:
                mesh_frames, _ = self.generate_meshes(x_0.unsqueeze(0), None, res=128)
            else:
                mesh_frames = []
                for x_0_frame in x_0:
                    grid = np.where(x_0_frame.cpu() > 0, True, False)
                    vox_grid = trimesh.voxel.VoxelGrid(grid)
                    if np.any(grid):
                        vox_mesh = vox_grid.marching_cubes
                        mesh_frames.append(vox_mesh)
                    else:
                        mesh_frames.append(vox_grid.as_boxes())
            pcs = []
            for mesh in mesh_frames:
                if len(mesh.vertices) > 0:
                    pc = mesh.sample(n_points)
                    pcs.append(pc)
                    vert = pc - np.mean(pc, axis=0, keepdims=True)
                    v_min = min(v_min, np.amin(vert))
                    v_max = max(v_max, np.amax(vert))
                else:
                    pcs.append([])

            pc_per_anim = []
            for j, pc in enumerate(pcs):
                if len(pc) > 0:
                    pc = normalize_vertices(pc, v_min, v_max)
                else:
                    pc = np.zeros((n_points, 3))
                pc_per_anim.append(pc)
            sample_pcs.append(pc_per_anim)
        sample_pcs = sample_pcs[: len(ref_pcs)]
        sample_pcs = np.array(sample_pcs)
        print(sample_pcs.shape, ref_pcs.shape)
        metrics = compute_all_metrics_4d(
            torch.tensor(sample_pcs).float().to(self.device),
            torch.tensor(ref_pcs).float().to(self.device),
            160,
            self.logger,
        )
        return metrics

    def calc_metrics(self, split_type, cond_embedding):

        orig_meshes_dir = f"orig_meshes/run_{wandb.run.name}"
        os.makedirs(orig_meshes_dir, exist_ok=True)

        # During validation, only use some of the val and train shapes for speed
        if split_type == "val" and self.cfg.val.num_samples is not None:
            test_object_names = test_object_names[: self.cfg.val.num_samples]
        elif split_type == "train" and self.cfg.val.num_samples is not None:
            test_object_names = test_object_names[: self.cfg.val.num_samples]
        n_points = self.cfg.val.num_points

        # Then process generated shapes
        sample_x_0s = []

        sample_x_0s = self.diff.ddim_sample_loop(
            self.model, cond_embedding, (1, *self.image_size[1:])
        )

        sample_x_0s = torch.vstack(sample_x_0s)
        torch.save(sample_x_0s, f"{orig_meshes_dir}/sample_x_0s.pth")
        print(sample_x_0s.shape)
        print("Sampled")
        print("Running marching cubes")


        return metrics

    def test_step(self, *args, **kwargs):
        if self.cfg.calculate_metric_on_test:
            metric_fn = (
                self.calc_metrics_4d
                if self.cfg.mlp_config.params.move
                else self.calc_metrics
            )
            metrics = metric_fn("test")
            print("test", metrics)
            for metric_name in metrics:
                self.log("test/" + metric_name, metrics[metric_name])

        # If it's baseline voxel diffusion, then output some shapes and exit
        if self.method == "raw_3d":
            x_0s = (
                self.diff.ddim_sample_loop(self.model, (32, *self.image_size[1:]))
                .cpu()
                .float()
            )
            print(
                "x_0s[0].stats",
                x_0s.min().item(),
                x_0s.max().item(),
                x_0s.mean().item(),
                x_0s.std().item(),
            )
            os.makedirs(f"gen_meshes/{wandb.run.name}")

            if self.cfg.mlp_config.params.move:
                rot_matrix = Rotation.from_euler("zyx", [45, 180, 90], degrees=True)
                for i, voxel_frames in enumerate(x_0s):
                    out_imgs = []
                    for voxel in voxel_frames:
                        grid = voxel.cpu().numpy()
                        vox_grid_mesh = self.grid_to_mesh(grid)
                        vox_grid_mesh.vertices = (
                            rot_matrix.apply(vox_grid_mesh.vertices) * 0.9
                        )
                        vox_grid_mesh.export(
                            f"gen_meshes/{wandb.run.name}/voxel_animation_{i}_{len(out_imgs)}.obj"
                        )
                        img, _ = render_mesh(vox_grid_mesh)
                        out_imgs.append(img)
                    self.logger.experiment.log(
                        {
                            f"generated_render_videos_{i}": wandb.Video(
                                np.transpose(np.array(out_imgs), axes=(0, 3, 1, 2)),
                                fps=12,
                            )
                        }
                    )
            else:
                imgs = []
                for vox_grid in x_0s:
                    vox_grid_mesh = self.grid_to_mesh(vox_grid[0])
                    # vox_grid_mesh.show()
                    vox_grid_mesh.export(f"gen_meshes/{wandb.run.name}/{len(imgs)}.obj")
                    img, _ = render_mesh(vox_grid_mesh)
                    imgs.append(img)
                self.logger.log_image(
                    "generated_renders", imgs, step=self.current_epoch
                )
            return
        # If it's HyperDiffusion, let's calculate some statistics on training dataset
        elif self.method == "hyper_3d":
            x_0s = []
            for i, img in enumerate(self.train_dt):
                x_0s.append(img[0])
            x_0s = torch.stack(x_0s).to(self.device)
            flat = x_0s.view(len(x_0s), -1)
            # return
            print(x_0s.shape, flat.shape)
            print("Variance With zero-padding")
            self.print_summary(flat, torch.var)
            print("Variance Without zero-padding")
            self.print_summary(flat[:, : Config.get("curr_weights")], torch.var)

            print("Mean With zero-padding")
            self.print_summary(flat, torch.mean)
            print("Mean Without zero-padding")
            self.print_summary(flat[:, : Config.get("curr_weights")], torch.mean)

            stdev = x_0s.flatten().std(unbiased=True).item()
            oai_coeff = (
                0.538 / stdev
            )  # 0.538 is the variance of ImageNet pixels scaled to [-1, 1]
            print(f"Standard Deviation: {stdev}")
            print(f"OpenAI Coefficient: {oai_coeff}")

            # Then, sampling some new shapes -> outputting and rendering them
            x_0s = self.diff.ddim_sample_loop(
                self.model, (16, *self.image_size[1:]), clip_denoised=False
            )
            x_0s = x_0s / self.cfg.normalization_factor

            print(
                "x_0s[0].stats",
                x_0s.min().item(),
                x_0s.max().item(),
                x_0s.mean().item(),
                x_0s.std().item(),
            )
            out_pc_imgs = []

            # Handle 4D generation
            if self.cfg.mlp_config.params.move:
                rot_matrix = Rotation.from_euler("zyx", [45, 180, 90], degrees=True)
                os.makedirs(f"gen_meshes/{wandb.run.name}")

                for sample_i, x_0 in enumerate(tqdm(x_0s)):
                    out_imgs = []
                    mesh_frames, _ = self.generate_meshes(
                        x_0.unsqueeze(0), None, res=180
                    )
                    if len(mesh_frames[0].vertices) == 0:
                        continue
                    for mesh in mesh_frames:
                        mesh.vertices = rot_matrix.apply(mesh.vertices)
                        mesh.vertices *= 2
                        mesh.export(
                            f"gen_meshes/{wandb.run.name}/obj_{sample_i}_frame_{len(out_imgs)}.obj"
                        )
                        # trimesh.smoothing.filter_laplacian(mesh, iterations=5)
                        img, _ = render_mesh(mesh)
                        out_imgs.append(img)
                    self.logger.experiment.log(
                        {
                            "generated_renders": wandb.Video(
                                np.transpose(np.array(out_imgs), axes=(0, 3, 1, 2)),
                                fps=12,
                            )
                        }
                    )
                return
            # Handle 3D generation
            else:
                out_imgs = []
                os.makedirs(f"gen_meshes/{wandb.run.name}")
                for x_0 in tqdm(x_0s):
                    mesh, _ = self.generate_meshes(x_0.unsqueeze(0), None, res=700)
                    mesh = mesh[0]
                    if len(mesh.vertices) == 0:
                        continue
                    mesh.vertices *= 2
                    mesh.export(f"gen_meshes/{wandb.run.name}/mesh_{len(out_imgs)}.obj")

                    # Scaling the chairs down so that they fit in the camera
                    if self.cfg.dataset == "03001627":
                        mesh.vertices *= 0.7
                    img, _ = render_mesh(mesh)

                    if len(mesh.vertices) > 0:
                        pc = torch.tensor(mesh.sample(2048))
                    else:
                        print("Empty mesh")
                        pc = torch.zeros(2048, 3)
                    pc_img, _ = render_mesh(pc)
                    out_imgs.append(img)
                    out_pc_imgs.append(pc_img)

            self.logger.log_image(
                "generated_renders", out_imgs, step=self.current_epoch
            )
            self.logger.log_image(
                "generated_renders_pc", out_pc_imgs, step=self.current_epoch
            )
