import numpy as np

from skimage.draw import polygon


def load_obj(path):

    vertices = []
    faces = []

    with open(path, "r") as f:

        for line in f:

            # 读取顶点
            if line.startswith("v "):

                parts = line.split()

                vertex = [
                    float(parts[1]),
                    float(parts[2]),
                    float(parts[3])
                ]

                vertices.append(vertex)

            # 读取三角面
            elif line.startswith("f "):

                parts = line.split()[1:]

                indices = []

                for part in parts:

                    vertex_id = int(part.split("/")[0])

                    # OBJ 从 1 开始编号
                    # Python 从 0 开始编号
                    indices.append(vertex_id - 1)

                if len(indices) == 3:
                    faces.append(indices)

    vertices = np.array(vertices, dtype=np.float32)

    faces = np.array(faces, dtype=np.int64)

    return vertices, faces


def render_front(vertices, faces, normals, resolution=256):

    depth = np.full(
        (resolution, resolution),
        -np.inf
    )

    face_map = np.full(
        (resolution, resolution),
        -1,
        dtype=np.int32
    )

    scale = (resolution - 1) / 2

    triangles = vertices[faces]

    for i, triangle in enumerate(triangles):

        normal = normals[i]

        # 跳过与视线接近平行的三角面
        if abs(normal[2]) < 0.001:
            continue

        # 将 [-1, 1] 映射到像素坐标
        px = (triangle[:, 0] + 1) * scale
        py = (triangle[:, 1] + 1) * scale

        # 找到三角形覆盖的所有像素
        rows, cols = polygon(
            py,
            px,
            shape=depth.shape
        )

        # 恢复像素对应的空间 x、y 坐标
        x = cols / scale - 1
        y = rows / scale - 1

        # 根据三角形所在平面的方程计算 z
        a = triangle[0]

        z = (
            np.dot(normal, a)
            - normal[0] * x
            - normal[1] * y
        ) / normal[2]

        # 保留最靠近相机的表面
        visible = z > depth[rows, cols]

        r = rows[visible]
        c = cols[visible]

        depth[r, c] = z[visible]

        face_map[r, c] = i

    return depth, face_map


def generate_camera_positions(
    num_views=100,
    radius=1.1
):

    positions = []

    offset = 2.0 / num_views

    increment = np.pi * (3.0 - np.sqrt(5.0))

    for i in range(num_views):

        y = i * offset - 1 + offset / 2

        r = np.sqrt(1 - y * y)

        phi = (i + 1) * increment

        x = np.cos(phi) * r

        z = np.sin(phi) * r

        positions.append([x, y, z])

    return np.array(positions) * radius


def camera_rotation(camera_position):

    # 局部 Z 轴，指向相机
    z_axis = camera_position / np.linalg.norm(
        camera_position
    )

    # 世界坐标系向上方向
    up = np.array([0.0, 1.0, 0.0])

    # 避免两个向量平行
    if abs(np.dot(up, z_axis)) > 0.999:
        up = np.array([0.0, 0.0, 1.0])

    # 叉积计算局部 X 轴
    x_axis = np.cross(up, z_axis)

    x_axis /= np.linalg.norm(x_axis)

    # 计算局部 Y 轴
    y_axis = np.cross(z_axis, x_axis)

    # 构建旋转矩阵
    R = np.column_stack([
        x_axis,
        y_axis,
        z_axis
    ])

    return R


def render_view(
    camera_position,
    vertices,
    faces,
    normals,
    resolution=256
):

    # 1. 构造旋转矩阵
    R = camera_rotation(camera_position)

    # 2. 将顶点和法向量旋转到相机朝向坐标系
    vertices_cam = vertices @ R

    normals_cam = normals @ R

    # 3. 复用之前实现的正交投影渲染器
    depth, face_map = render_front(
        vertices_cam,
        faces,
        normals_cam,
        resolution
    )

    # 4. 获取有效像素
    rows, cols = np.where(face_map >= 0)

    scale = (resolution - 1) / 2

    # 5. 恢复可见点坐标
    x = cols / scale - 1
    y = rows / scale - 1
    z = depth[rows, cols]

    points_cam = np.column_stack([x, y, z])

    # 6. 获得可见三角面的法向量
    visible_faces = face_map[rows, cols]

    visible_normals_cam = normals_cam[
        visible_faces
    ].copy()

    # 7. 朝向相机修正法向量
    flip = visible_normals_cam[:, 2] < 0

    visible_normals_cam[flip] *= -1

    # 8. 将可见点和法向量恢复到世界坐标系
    points_world = points_cam @ R.T

    normals_world = visible_normals_cam @ R.T

    # 9. 验证世界坐标系下的法向方向
    view = camera_position / np.linalg.norm(
        camera_position
    )

    assert np.all(normals_world @ view > 0)

    # 10. 获取用于可视化的实际深度
    depth_image = np.full_like(depth, np.nan)

    depth_image[rows, cols] = (
        np.linalg.norm(camera_position) - z
    )

    return points_world, normals_world, depth_image
