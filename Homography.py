import cv2
import numpy as np
import argparse

# ============================================================
# グローバル変数
# ============================================================
# UI上で操作する4点。
# 点の順番は必ず以下で扱う。
#   0: 左上 LT
#   1: 右上 RT
#   2: 右下 RB
#   3: 左下 LB
# この順番が，射影変換の入力点 src_pts の順番になる。
clicked_points = []

# 現在ドラッグ中の点番号。
# ドラッグしていないときは None。
dragging_point_index = None

# 四隅の赤丸ハンドルの半径。
# この範囲内をクリックすると「その点をつかんだ」と判定する。
HANDLE_RADIUS = 12

# 射影変換行列。
# 4点が決まったタイミングで cv2.getPerspectiveTransform() により計算する。
# 以後，4点が変わらない限り同じ行列を使い回す。
homography_matrix = None

# 鳥瞰画像の出力サイズ。
# 形式は (width, height)。
# cv2.warpPerspective() の第3引数に渡す。
bird_size = None

# 射影変換行列を再計算する必要があるかどうかのフラグ。
# 点をドラッグしたら True にし，行列を計算したら False にする。
homography_dirty = True

# 実寸指定用の変数。
# real_width / real_height が指定されている場合，鳥瞰画像の出力サイズを実寸ベースで決める。
# 指定されていない場合は，画像上の4辺の長さから自然なサイズを推定する。
real_width = None
real_height = None

# 実寸1単位あたり何pxで鳥瞰画像を作るか。
# デフォルトは 1.0 なので，単位が mm の場合は 1mm = 1px。
px_per_unit = 1.0

# 実寸の単位名。計算には直接使わず，表示用として使う。
real_unit = "mm"


def parse_args():
    """
    コマンドライン引数を読み取る。
    --image を指定した場合は画像1枚を入力として使用する。
    指定しない場合はWebカメラを使用する。
    """
    # このプログラムは2種類の入力に対応する。
    #   1. --image を指定する静止画像モード
    #   2. --image を指定しないWebカメラモード
    #
    # 実寸を指定する場合は --real-width と --real-height を両方指定する。
    # 例: 15cm x 21cm の領域なら，デフォルト単位が mm なので 150 x 210 と指定する。
    parser = argparse.ArgumentParser(description="4点指定による射影変換デモ")
    parser.add_argument(
        "--image",
        type=str,
        default=None,
        help="入力画像のパス。指定しない場合はWebカメラを使用する。",
    )
    parser.add_argument(
        "--real-width",
        type=float,
        default=None,
        help="鳥瞰変換したい平面の実際の横幅。例: 30.0",
    )
    parser.add_argument(
        "--real-height",
        type=float,
        default=None,
        help="鳥瞰変換したい平面の実際の縦幅。例: 20.0",
    )
    parser.add_argument(
        "--px-per-unit",
        type=float,
        default=1.0,
        help="実寸1単位あたりの出力画素数。指定しない場合は1単位=1px。例: 単位mmなら1mm=1px。",
    )
    parser.add_argument(
        "--unit",
        type=str,
        default="mm",
        help="実寸の単位表示。指定しない場合はmm。例: cm, mm, m",
    )
    return parser.parse_args()


def select_camera_id(camera_id_min=0, camera_id_max=5):
    """
    指定範囲のカメラ番号を順番に確認し、
    開けたカメラ番号の最大値を返す。
    """
    # OpenCVでは接続されたカメラが 0, 1, 2... の番号で扱われる。
    # ただし環境によってどの番号がどのカメラになるか変わるため，
    # 0〜5番を実際に開いてみて，フレーム取得まで成功した番号だけを候補にする。
    # 最終的には「開けた番号の最大値」を使用する。
    available_camera_ids = []

    for camera_id in range(camera_id_min, camera_id_max + 1):
        cap = cv2.VideoCapture(camera_id)

        if cap.isOpened():
            ret, _ = cap.read()
            if ret:
                available_camera_ids.append(camera_id)
                print(f"Camera {camera_id}: available")
            else:
                print(f"Camera {camera_id}: opened but frame cannot be read")
        else:
            print(f"Camera {camera_id}: unavailable")

        cap.release()

    if not available_camera_ids:
        return None

    selected_camera_id = max(available_camera_ids)
    print(f"Selected camera ID: {selected_camera_id}")
    return selected_camera_id


def initialize_default_quad(frame_w, frame_h):
    """
    初期状態で操作しやすい四角形を画面中央に配置する。
    点の順番は 左上 -> 右上 -> 右下 -> 左下。
    """
    global clicked_points, homography_dirty

    # 画面中央に，幅・高さが画面の約半分になる初期四角形を作る。
    # ユーザーはこの四角形の4隅をドラッグして，対象領域の四隅へ合わせる。
    # これにより，対象の四隅を最初から正確にクリックする必要がなくなる。
    margin_x = int(frame_w * 0.25)
    margin_y = int(frame_h * 0.25)

    clicked_points = [
        [margin_x, margin_y],
        [frame_w - margin_x, margin_y],
        [frame_w - margin_x, frame_h - margin_y],
        [margin_x, frame_h - margin_y],
    ]
    homography_dirty = True


def find_nearest_point_index(x, y, points, max_distance=HANDLE_RADIUS):
    """
    マウス座標に最も近い制御点の番号を返す。
    max_distance より遠い場合は None を返す。
    """
    # マウス座標と各制御点とのユークリッド距離を計算し，最も近い点を探す。
    # ただし，距離が HANDLE_RADIUS より大きい場合は「どの点も選択していない」とみなす。
    if len(points) == 0:
        return None

    mouse_pos = np.array([x, y], dtype=np.float32)
    pts = np.array(points, dtype=np.float32)
    distances = np.linalg.norm(pts - mouse_pos, axis=1)
    nearest_index = int(np.argmin(distances))

    if distances[nearest_index] <= max_distance:
        return nearest_index

    return None


def mouse_callback(event, x, y, flags, param):
    """
    左側の入力映像上に表示された四角形の頂点をドラッグして移動する。
    右側の鳥瞰画像側を操作した場合は無視する。
    """
    # OpenCVのマウスイベント処理。
    # 左側の入力画像/映像に表示された赤丸ハンドルをドラッグして，
    # 射影変換に使う4点 clicked_points を更新する。
    #
    # 画面は np.hstack() により「左: 入力」「右: 鳥瞰」で横結合されている。
    # そのため，x座標が frame_w 以上なら右側の鳥瞰画像領域なので，操作対象外にする。
    global clicked_points, dragging_point_index, homography_dirty

    frame_w = param["frame_w"]
    frame_h = param["frame_h"]

    # 右側の鳥瞰画像領域は操作対象外
    if x >= frame_w:
        if event == cv2.EVENT_LBUTTONUP:
            dragging_point_index = None
        return

    # 入力画像領域からはみ出さないようにする
    x = int(np.clip(x, 0, frame_w - 1))
    y = int(np.clip(y, 0, frame_h - 1))

    if event == cv2.EVENT_LBUTTONDOWN:
        dragging_point_index = find_nearest_point_index(x, y, clicked_points)

        # 制御点の近くではない場所をクリックした場合は，最も近い点をその場所へ移動する。
        # これにより「点をつかみ損ねた」場合でも直感的に調整できる。
        if dragging_point_index is None and len(clicked_points) == 4:
            mouse_pos = np.array([x, y], dtype=np.float32)
            pts = np.array(clicked_points, dtype=np.float32)
            dragging_point_index = int(np.argmin(np.linalg.norm(pts - mouse_pos, axis=1)))

        if dragging_point_index is not None:
            clicked_points[dragging_point_index] = [x, y]
            homography_dirty = True
            print(f"Move point {dragging_point_index + 1}: ({x}, {y})")

    elif event == cv2.EVENT_MOUSEMOVE:
        if dragging_point_index is not None:
            clicked_points[dragging_point_index] = [x, y]
            homography_dirty = True

    elif event == cv2.EVENT_LBUTTONUP:
        if dragging_point_index is not None:
            clicked_points[dragging_point_index] = [x, y]
            homography_dirty = True
            print(f"Fix point {dragging_point_index + 1}: ({x}, {y})")
        dragging_point_index = None


def order_points(points):
    """
    4点を 左上・右上・右下・左下 の順に並べ替える
    """
    # 現在のUI方式では，射影変換本体ではこの関数を使っていない。
    # 理由は，UI上の4点がすでに
    #   左上 -> 右上 -> 右下 -> 左下
    # の順番で管理されているため。
    #
    # この関数は，クリック順がバラバラな4点を自動整列したい場合のために残している。
    pts = np.array(points, dtype=np.float32)

    s = pts.sum(axis=1)
    diff = np.diff(pts, axis=1)

    ordered = np.zeros((4, 2), dtype=np.float32)
    ordered[0] = pts[np.argmin(s)]      # 左上
    ordered[2] = pts[np.argmax(s)]      # 右下
    ordered[1] = pts[np.argmin(diff)]   # 右上
    ordered[3] = pts[np.argmax(diff)]   # 左下

    return ordered


def get_destination_size(src_pts):
    """
    鳥瞰画像の出力サイズを決める。

    real_width / real_height が指定されている場合:
        実寸ベースで出力サイズを決める。
        例: real_width=30, px_per_unit=10 なら横幅300px。

    real_width / real_height が未指定の場合:
        入力画像上の4点の辺長から自然な横幅・縦幅を計算する。
    """
    # 鳥瞰画像の縦横比はここで決まる。
    #
    # real_width / real_height が指定されている場合:
    #   実物の縦横比を優先する。
    #   例: real_width=150, real_height=210, px_per_unit=1
    #       → 出力サイズは 150px x 210px。
    #
    # real_width / real_height が未指定の場合:
    #   画像上の4点の辺長から出力サイズを推定する。
    #   これは見た目確認用であり，実寸の縦横比を保証するものではない。
    if real_width is not None and real_height is not None:
        dst_w = int(round(real_width * px_per_unit))
        dst_h = int(round(real_height * px_per_unit))
    else:
        lt, rt, rb, lb = src_pts

        width_top = np.linalg.norm(rt - lt)
        width_bottom = np.linalg.norm(rb - lb)
        height_right = np.linalg.norm(rb - rt)
        height_left = np.linalg.norm(lb - lt)

        dst_w = int(max(width_top, width_bottom))
        dst_h = int(max(height_right, height_left))

    # 極端に小さい値になるとwarpPerspectiveが失敗するため，下限を設ける
    dst_w = max(dst_w, 1)
    dst_h = max(dst_h, 1)

    return dst_w, dst_h


def transform_point_by_homography(point, M):
    """
    画像上の1点を射影変換行列Mで変換する。
    戻り値は鳥瞰画像上のpx座標。
    """
    # 射影変換では，通常の2次元座標 (x, y) を同次座標 (x, y, 1) にして扱う。
    # M @ src の結果は (X, Y, W) になるため，最後に W で割って (X/W, Y/W) に戻す。
    # これにより，画像上の点が鳥瞰画像上のどこに移るかを確認できる。
    x, y = point
    src = np.array([x, y, 1.0], dtype=np.float64)
    dst = M @ src
    dst = dst / dst[2]
    return dst[:2]


def update_homography_if_needed():
    """
    クリックされた4点から射影変換行列を作成する。
    4点が変わっていない場合は再計算しない。
    """
    # この関数は，射影変換行列 M を必要なときだけ作るための関数。
    #
    # 4点がドラッグされるたびに homography_dirty=True になる。
    # その状態でこの関数が呼ばれると，Mを再計算する。
    #
    # 逆に，4点が変わっていない場合は既存の M を使い回す。
    # リアルタイム処理では毎フレーム getPerspectiveTransform() を呼ばない方が軽い。
    global homography_matrix, bird_size, homography_dirty

    if len(clicked_points) != 4:
        homography_matrix = None
        bird_size = None
        return False

    if not homography_dirty and homography_matrix is not None and bird_size is not None:
        return True

    # UI上の点順をそのまま使う。
    # 順番は 左上 -> 右上 -> 右下 -> 左下。
    src_pts = np.array(clicked_points, dtype=np.float32)
    dst_w, dst_h = get_destination_size(src_pts)

    dst_pts = np.array([
        [0, 0],
        [dst_w - 1, 0],
        [dst_w - 1, dst_h - 1],
        [0, dst_h - 1]
    ], dtype=np.float32)

    homography_matrix = cv2.getPerspectiveTransform(src_pts, dst_pts)
    bird_size = (dst_w, dst_h)
    homography_dirty = False

    # 変換行列と4隅の変換結果は，4点が決まったタイミングだけ出力する。
    np.set_printoptions(precision=5, suppress=True)
    print("Homography matrix M:")
    print(homography_matrix)
    for i, src_pt in enumerate(src_pts, start=1):
        dst_pt = transform_point_by_homography(src_pt, homography_matrix)
        if real_width is not None and real_height is not None:
            real_x = dst_pt[0] / px_per_unit
            real_y = dst_pt[1] / px_per_unit
            print(
                f"corner {i}: image({src_pt[0]:.1f}, {src_pt[1]:.1f}) "
                f"-> bird_px({dst_pt[0]:.1f}, {dst_pt[1]:.1f}) "
                f"-> real({real_x:.2f}, {real_y:.2f}) {real_unit}"
            )
        else:
            print(
                f"corner {i}: image({src_pt[0]:.1f}, {src_pt[1]:.1f}) "
                f"-> bird_px({dst_pt[0]:.1f}, {dst_pt[1]:.1f})"
            )

    return True


def make_bird_view(frame):
    """
    クリック済みの4点から鳥瞰画像を作成する。
    4点未満の場合はNoneを返す。

    4点が決まった後は射影変換行列を使い回し，
    毎フレームではwarpPerspectiveだけを実行する。
    """
    # 実際に鳥瞰画像を作る関数。
    #
    # まず update_homography_if_needed() で射影変換行列 M が利用可能か確認する。
    # M が利用可能なら，現在の入力フレームに対して cv2.warpPerspective() を適用する。
    #
    # カメラ入力時はこの関数が毎フレーム呼ばれるため，
    # ここはリアルタイム鳥瞰変換の本体になる。
    if not update_homography_if_needed():
        return None

    dst_w, dst_h = bird_size
    bird_view = cv2.warpPerspective(
        frame,
        homography_matrix,
        (dst_w, dst_h),
        flags=cv2.INTER_LINEAR
    )

    return bird_view


# 表示用の補助関数。
# 鳥瞰画像そのもののサイズは real_width / real_height などで決まるが，
# そのままでは左側の入力画像と高さが合わず，横に並べづらい。
# そこで，鳥瞰画像の縦横比を保ったまま，入力画像と同じサイズの黒背景キャンバス内に配置する。
def fit_image_to_canvas(image, canvas_w, canvas_h):
    """
    縦横比を保ったまま，画像を指定サイズの黒背景キャンバス内に収める。
    表示用リサイズで鳥瞰画像の縦横比が壊れることを防ぐ。
    """
    image_h, image_w = image.shape[:2]

    if image_w <= 0 or image_h <= 0:
        return np.zeros((canvas_h, canvas_w, 3), dtype=np.uint8)

    scale = min(canvas_w / image_w, canvas_h / image_h)
    resized_w = max(int(round(image_w * scale)), 1)
    resized_h = max(int(round(image_h * scale)), 1)

    resized = cv2.resize(image, (resized_w, resized_h), interpolation=cv2.INTER_LINEAR)
    canvas = np.zeros((canvas_h, canvas_w, 3), dtype=np.uint8)

    x_offset = (canvas_w - resized_w) // 2
    y_offset = (canvas_h - resized_h) // 2
    canvas[y_offset:y_offset + resized_h, x_offset:x_offset + resized_w] = resized

    return canvas


def draw_selected_points(frame, points):
    """
    入力映像上にクリック点と四角形を描画する
    """
    # 入力画像/映像の上に，操作用の四角形を重ねて描画する。
    # 赤丸がドラッグ可能な制御点，緑線が射影変換対象の四角形。
    # この描画はUI表示用であり，射影変換そのものには影響しない。
    output = frame.copy()

    for i, p in enumerate(points):
        x, y = p
        cv2.circle(output, (x, y), HANDLE_RADIUS, (0, 0, 255), 2)
        cv2.circle(output, (x, y), 3, (0, 0, 255), -1)
        cv2.putText(
            output,
            str(i + 1),
            (x + 8, y - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 0, 255),
            2
        )

    if len(points) == 4:
        poly = np.array(points, dtype=np.int32)
        cv2.polylines(output, [poly], True, (0, 255, 0), 2)

        labels = ["LT", "RT", "RB", "LB"]
        for p, label in zip(poly, labels):
            x, y = p
            cv2.putText(
                output,
                label,
                (x + 10, y + 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2
            )

    return output


def process_frame(frame):
    """
    1フレーム分の入力画像から表示用画像を作成する。
    左側に入力画像，右側に鳥瞰画像を並べた画像を返す。
    """
    # 画像入力・カメラ入力のどちらでも，最終的にこの関数で1フレーム分の表示画像を作る。
    #
    # 処理内容:
    #   1. 左側表示用に，入力画像へ四角形UIを描画する。
    #   2. 4点から鳥瞰画像を作る。
    #   3. 鳥瞰画像を右側表示用キャンバスに収める。
    #   4. 左右を横に結合して1枚の表示画像にする。
    frame_h, frame_w = frame.shape[:2]

    input_display = draw_selected_points(frame, clicked_points)

    # 鳥瞰画像を生成する。
    # 4点未満の場合は黒画像を表示する。
    bird_view = make_bird_view(frame)
    if bird_view is None:
        bird_view = np.zeros_like(frame)
    else:
        # 入力画像と横に並べるため，表示用キャンバスに収める。
        # cv2.resize(bird_view, (frame_w, frame_h)) で直接リサイズすると，
        # 150mm x 210mm のような長方形でも表示上は入力画像と同じ比率に引き伸ばされる。
        # そのため，縦横比を保ったまま黒背景キャンバス内に配置する。
        bird_view = fit_image_to_canvas(bird_view, frame_w, frame_h)

    combined = np.hstack((input_display, bird_view))

    cv2.putText(
        combined,
        "Input",
        (20, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.0,
        (0, 255, 255),
        2
    )

    cv2.putText(
        combined,
        "Bird View",
        (frame_w + 20, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.0,
        (0, 255, 255),
        2
    )

    return combined


def main():
    global clicked_points, homography_matrix, bird_size, homography_dirty
    global real_width, real_height, px_per_unit, real_unit
    args = parse_args()

    # コマンドライン引数で受け取った実寸情報をグローバル変数へ反映する。
    # 各関数から参照できるようにするため，このプログラムでは簡単のためグローバル変数で管理している。
    real_width = args.real_width
    real_height = args.real_height
    px_per_unit = args.px_per_unit
    real_unit = args.unit

    if (real_width is None) != (real_height is None):
        print("--real-width と --real-height は両方指定してください。")
        return

    if px_per_unit <= 0:
        print("--px-per-unit は0より大きい値を指定してください。")
        return

    if real_width is not None and real_height is not None:
        print("実寸指定モード")
        print(f"real_width  = {real_width} {real_unit}")
        print(f"real_height = {real_height} {real_unit}")
        print(f"scale       = {px_per_unit} px/{real_unit}")

    window_name = "Input and Bird View"

    # =========================
    # 画像1枚を入力する場合
    # =========================
    if args.image is not None:
        frame = cv2.imread(args.image)

        if frame is None:
            print(f"画像を読み込めませんでした: {args.image}")
            return

        frame_h, frame_w = frame.shape[:2]
        initialize_default_quad(frame_w, frame_h)
        mouse_param = {"frame_w": frame_w, "frame_h": frame_h}

        cv2.namedWindow(window_name)
        cv2.setMouseCallback(window_name, mouse_callback, mouse_param)

        print("画像入力モード")
        print("左側の入力画像に表示された四角形の頂点をドラッグして対象の四隅に合わせてください。")
        print("点の意味：1=左上, 2=右上, 3=右下, 4=左下")
        print("r : 点をリセット")
        print("s : 鳥瞰画像を保存")
        if real_width is not None and real_height is not None:
            print("実寸指定あり: 鳥瞰画像上の座標 / px_per_unit が実座標になります。")
        print("q : 終了")

        # 静止画像モードでも，UI操作を反映するためにループ表示する。
        # frame 自体は毎回同じ画像だが，ドラッグで clicked_points が変わるため，
        # process_frame(frame) の結果は操作に応じて更新される。
        while True:
            combined = process_frame(frame)
            cv2.imshow(window_name, combined)

            key = cv2.waitKey(20) & 0xFF

            if key == ord("r"):
                initialize_default_quad(frame_w, frame_h)
                homography_matrix = None
                bird_size = None
                homography_dirty = True
                print("四角形を初期位置に戻しました。")

            elif key == ord("s"):
                if len(clicked_points) != 4:
                    print("保存するには4点をクリックしてください。")
                else:
                    bird_view = make_bird_view(frame)
                    if bird_view is None:
                        print("鳥瞰画像を作成できませんでした。")
                    else:
                        cv2.imwrite("bird_view_output.png", bird_view)
                        print("bird_view_output.png として保存しました。")

            elif key == ord("q"):
                break

        cv2.destroyAllWindows()
        return

    # =========================
    # Webカメラを入力する場合
    # =========================
    camera_id = select_camera_id()

    if camera_id is None:
        print("0〜5番の範囲で使用可能なカメラが見つかりませんでした。")
        return

    cap = cv2.VideoCapture(camera_id)

    if not cap.isOpened():
        print(f"カメラを開けませんでした。CAMERA_ID={camera_id}を確認してください。")
        return

    ret, frame = cap.read()
    if not ret:
        print("カメラ画像を取得できませんでした。")
        cap.release()
        return

    frame_h, frame_w = frame.shape[:2]
    initialize_default_quad(frame_w, frame_h)

    # マウスコールバックで左画面の幅と高さを使う
    mouse_param = {"frame_w": frame_w, "frame_h": frame_h}

    cv2.namedWindow(window_name)
    cv2.setMouseCallback(window_name, mouse_callback, mouse_param)

    print("カメラ入力モード")
    print("左側の入力映像に表示された四角形の頂点をドラッグして対象の四隅に合わせてください。")
    print("点の意味：1=左上, 2=右上, 3=右下, 4=左下")
    print("r : 点をリセット")
    print("q : 終了")
    if real_width is not None and real_height is not None:
        print("実寸指定あり: 鳥瞰画像上の座標 / px_per_unit が実座標になります。")

    # カメラ入力モードでは，ここからリアルタイム処理に入る。
    # 毎ループでカメラから1フレーム取得し，現在の射影変換行列で鳥瞰画像に変換する。
    # 4点をドラッグした場合は homography_dirty=True になり，次フレームでMが再計算される。
    while True:
        ret, frame = cap.read()

        if not ret:
            print("カメラ画像を取得できませんでした。")
            break

        combined = process_frame(frame)
        cv2.imshow(window_name, combined)

        key = cv2.waitKey(1) & 0xFF

        if key == ord("r"):
            initialize_default_quad(frame_w, frame_h)
            homography_matrix = None
            bird_size = None
            homography_dirty = True
            print("四角形を初期位置に戻しました。")

        elif key == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()