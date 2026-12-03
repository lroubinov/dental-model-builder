"""Run the official DentalModelSeg weights locally with aligned face indices."""

import torch
from pytorch3d.renderer import TexturesVertex, look_at_rotation
from pytorch3d.structures import Meshes
from shapeaxi import dental_model_seg, saxi_nets_lightning


def render_same_view(self, vertices, faces, normals):
    meshes = Meshes(verts=vertices, faces=faces, textures=TexturesVertex(verts_features=normals))
    images, face_ids = [], []
    for index, position in enumerate(self.ico_verts, 1):
        position = position.unsqueeze(0)
        rotation = look_at_rotation(position, device=vertices.device)
        translation = -torch.bmm(rotation.transpose(1, 2), position[:, :, None])[:, :, 0]
        camera = {"R": rotation, "T": translation}
        fragments = self.renderer.rasterizer(meshes, **camera)
        colors = self.renderer.shader(fragments, meshes, **camera)
        frame = torch.cat((colors[..., :3], fragments.zbuf), dim=-1)
        images.append(frame.permute(0, 3, 1, 2))
        face_ids.append(fragments.pix_to_face.permute(0, 3, 1, 2))
        if index == 1 or index % 8 == 0 or index == len(self.ico_verts):
            print(f"Rendered view {index}/{len(self.ico_verts)}.", flush=True)
    return torch.stack(images, dim=1), torch.stack(face_ids, dim=1)


if __name__ == "__main__":
    torch.set_num_threads(6)
    saxi_nets_lightning.DentalModelSeg.render = render_same_view
    dental_model_seg.cml()
