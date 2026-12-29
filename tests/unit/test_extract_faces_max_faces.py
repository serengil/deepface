"""DeepFace.extract_faces limits the returned faces to the largest max_faces ones."""

# project dependencies
from deepface import DeepFace


def area(face):
    return face["facial_area"]["w"] * face["facial_area"]["h"]


def test_extract_faces_max_faces_keeps_the_largest_face():
    all_faces = DeepFace.extract_faces("dataset/couple.jpg")

    faces = DeepFace.extract_faces("dataset/couple.jpg", max_faces=1)

    assert len(all_faces) > 1
    assert len(faces) == 1
    assert area(faces[0]) == max(area(face) for face in all_faces)


def test_extract_faces_max_faces_applies_to_each_image_in_a_batch():
    faces = DeepFace.extract_faces(
        ["dataset/couple.jpg", "dataset/selfie-many-people.jpg"], max_faces=2
    )

    assert all(len(image_faces) <= 2 for image_faces in faces)
    assert len(faces[0]) == 2
