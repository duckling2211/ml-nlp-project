"""FastAPI routes for Student/Admin auth, social feed, #tagging, all-model scoring, and model-filtered lecturer analytics."""

from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, HTTPException, Query, Request, Response
from pydantic import BaseModel, Field

from api.aspects import analyze_aspects, is_inquiry_question
from api.schemas import MAX_TEXT_LENGTH, ModelId

SESSION_COOKIE = "vsfc_demo_session"
MODEL_PRIORITY = ("phobert_ens_ls_v2", "phobert_weighted", "logreg", "linear_svm")
router = APIRouter()


class RegisterRequest(BaseModel):
    username: str = Field(..., min_length=3, max_length=64)
    password: str = Field(..., min_length=4, max_length=128)
    display_name: str = Field(default="", max_length=80)


class LoginRequest(BaseModel):
    username: str = Field(..., min_length=3, max_length=64)
    password: str = Field(..., min_length=4, max_length=128)
    role_tab: Literal["student", "admin"] = "student"


class PostCreateRequest(BaseModel):
    content: str = Field(..., min_length=1, max_length=MAX_TEXT_LENGTH)
    model_id: ModelId | None = None
    top_k: int = Field(default=12, ge=1, le=25)


class CommentCreateRequest(BaseModel):
    content: str = Field(..., min_length=1, max_length=MAX_TEXT_LENGTH)
    model_id: ModelId | None = None
    top_k: int = Field(default=12, ge=1, le=25)


class LecturerRenameRequest(BaseModel):
    name: str = Field(..., min_length=2, max_length=120)
    title: str | None = Field(default=None, max_length=40)


def _store(request: Request):
    return request.app.state.demo_store


def _available_model_ids(request: Request) -> list[str]:
    hub = request.app.state.hub
    ordered = [m for m in MODEL_PRIORITY if hub.model_info.get(m, {}).get("available")]
    for m, info in hub.model_info.items():
        if info.get("available") and m not in ordered:
            ordered.append(m)
    return ordered


def _resolve_model_id(request: Request, requested: str | None) -> str:
    hub = request.app.state.hub
    if requested:
        hub.require_available(requested)
        return requested
    avail = _available_model_ids(request)
    if avail:
        return avail[0]
    raise HTTPException(status_code=503, detail="Không có mô hình suy luận nào sẵn sàng.")


def _resolve_view_model_id(request: Request, requested: str | None) -> str | None:
    if requested:
        request.app.state.hub.require_available(requested)
        return requested
    avail = _available_model_ids(request)
    return avail[0] if avail else None


def _current_user(request: Request):
    token = request.cookies.get(SESSION_COOKIE)
    auth_header = request.headers.get("authorization", "")
    if not token and auth_header.lower().startswith("bearer "):
        token = auth_header[7:].strip()
    return _store(request).get_session_user(token)


def _require_user(request: Request):
    user = _current_user(request)
    if not user:
        raise HTTPException(status_code=401, detail="Vui lòng đăng nhập để tiếp tục.")
    return user


def _require_admin(request: Request):
    user = _require_user(request)
    if user["role"] != "admin":
        raise HTTPException(status_code=403, detail="Chỉ tài khoản Admin mới có quyền thực hiện thao tác này.")
    return user


def _analyze_tagged_segments(request: Request, content: str, requested_model: str | None, top_k: int):
    """Score every non-inquiry tagged segment across ALL available models so views stay consistent per model."""
    segments = _store(request).extract_lecturer_segments(content)
    analyzed_items: list[dict] = []
    any_analyzed, any_skipped = False, False
    primary_model: str | None = None
    analyzed_models: list[str] = []

    if segments:
        hub = request.app.state.hub
        all_models: list[str] | None = None

        for seg in segments:
            if is_inquiry_question(seg["raw_segment"]):
                any_skipped = True
                analyzed_items.append(
                    {
                        "lecturer": seg["lecturer"],
                        "analyzed_text": seg["analyzed_text"],
                        "prediction_result": None,
                        "aspect_results": [],
                    }
                )
                continue

            if all_models is None:
                primary_model = _resolve_model_id(request, requested_model)
                avail = _available_model_ids(request)
                all_models = [primary_model] + [m for m in avail if m != primary_model]
                analyzed_models = list(all_models)

            for mid in all_models:
                pred = hub.predict_one(seg["analyzed_text"], mid, top_k=top_k, explain=True)
                aspects = analyze_aspects(seg["analyzed_text"], hub, mid)
                any_analyzed = True
                analyzed_items.append(
                    {
                        "lecturer": seg["lecturer"],
                        "analyzed_text": seg["analyzed_text"],
                        "prediction_result": pred,
                        "aspect_results": aspects,
                    }
                )

    return analyzed_items, any_analyzed, any_skipped, primary_model, analyzed_models


# ---- Auth ----
@router.post("/api/auth/register")
def register(req: RegisterRequest, request: Request, response: Response):
    store = _store(request)
    try:
        user = store.create_student(req.username, req.password, req.display_name)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    token = store.create_session(user["id"])
    response.set_cookie(SESSION_COOKIE, token, httponly=True, samesite="lax", max_age=7 * 24 * 3600)
    return {"user": user, "token": token}


@router.post("/api/auth/login")
def login(req: LoginRequest, request: Request, response: Response):
    store = _store(request)
    user = store.authenticate(req.username, req.password)
    if not user:
        raise HTTPException(status_code=401, detail="Sai tên đăng nhập hoặc mật khẩu.")
    if user["role"] != req.role_tab:
        expected = "Admin" if req.role_tab == "admin" else "Sinh viên"
        raise HTTPException(
            status_code=403,
            detail=f"Tài khoản này không thuộc tab {expected}. Vui lòng chọn đúng tab đăng nhập.",
        )
    token = store.create_session(user["id"])
    response.set_cookie(SESSION_COOKIE, token, httponly=True, samesite="lax", max_age=7 * 24 * 3600)
    return {"user": user, "token": token}


@router.post("/api/auth/logout")
def logout(request: Request, response: Response):
    token = request.cookies.get(SESSION_COOKIE)
    _store(request).delete_session(token)
    response.delete_cookie(SESSION_COOKIE)
    return {"status": "ok"}


@router.get("/api/auth/me")
def me(request: Request):
    return {"user": _current_user(request)}


# ---- Social Feed (Trang chủ) ----
@router.get("/api/posts")
def list_posts(
    request: Request,
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=10, ge=1, le=50),
):
    user = _require_user(request)
    return _store(request).list_posts(page=page, page_size=page_size, viewer_id=user["id"])


@router.post("/api/posts")
def create_post(req: PostCreateRequest, request: Request):
    user = _require_user(request)
    content = req.content.strip()
    if not content:
        raise HTTPException(status_code=422, detail="Nội dung bài viết không được để trống.")
    analyzed_items, any_analyzed, any_skipped, primary_model, analyzed_models = _analyze_tagged_segments(
        request, content, req.model_id, req.top_k
    )
    post = _store(request).create_post(user["id"], content, analyzed_items=analyzed_items)
    first_scored = next(
        (
            x
            for x in analyzed_items
            if x["prediction_result"] is not None
            and (primary_model is None or x["prediction_result"]["model_id"] == primary_model)
        ),
        None,
    )
    return {
        "post": post,
        "analyzed": any_analyzed,
        "skipped_inquiry": any_skipped and not any_analyzed,
        "analyzed_models": analyzed_models,
        "model_id": primary_model,
        "prediction": first_scored["prediction_result"]["prediction"] if first_scored else None,
        "aspects": first_scored["aspect_results"] if first_scored else [],
    }


@router.delete("/api/posts/{post_id}")
def delete_post(post_id: int, request: Request):
    _require_admin(request)
    if not _store(request).delete_post(post_id):
        raise HTTPException(status_code=404, detail="Không tìm thấy bài viết.")
    return {"status": "deleted", "post_id": post_id}


@router.post("/api/posts/{post_id}/react")
def react_post(post_id: int, request: Request):
    user = _require_user(request)
    try:
        return _store(request).toggle_reaction(post_id, user["id"])
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.post("/api/posts/{post_id}/comments")
def create_comment(post_id: int, req: CommentCreateRequest, request: Request):
    user = _require_user(request)
    content = req.content.strip()
    if not content:
        raise HTTPException(status_code=422, detail="Nội dung bình luận không được để trống.")
    analyzed_items, any_analyzed, any_skipped, primary_model, analyzed_models = _analyze_tagged_segments(
        request, content, req.model_id, req.top_k
    )
    try:
        post = _store(request).create_comment(post_id, user["id"], content, analyzed_items=analyzed_items)
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    first_scored = next(
        (
            x
            for x in analyzed_items
            if x["prediction_result"] is not None
            and (primary_model is None or x["prediction_result"]["model_id"] == primary_model)
        ),
        None,
    )
    return {
        "post": post,
        "analyzed": any_analyzed,
        "skipped_inquiry": any_skipped and not any_analyzed,
        "analyzed_models": analyzed_models,
        "model_id": primary_model,
        "prediction": first_scored["prediction_result"]["prediction"] if first_scored else None,
        "aspects": first_scored["aspect_results"] if first_scored else [],
    }


@router.delete("/api/comments/{comment_id}")
def delete_comment(comment_id: int, request: Request):
    _require_admin(request)
    if not _store(request).delete_comment(comment_id):
        raise HTTPException(status_code=404, detail="Không tìm thấy bình luận.")
    return {"status": "deleted", "comment_id": comment_id}


# ---- Lecturers (Giảng viên — filtered by active model_id) ----
@router.get("/api/lecturers/filters")
def lecturer_filters(request: Request):
    _require_user(request)
    return _store(request).lecturer_filters()


@router.get("/api/lecturers/suggest")
def suggest_lecturers(request: Request, q: str = Query(default="")):
    _require_user(request)
    needle = q.strip().lower()
    items = _store(request).all_lecturers_brief()
    if needle:
        items = [l for l in items if needle in l["name"].lower() or needle in l["full_name"].lower()]
    return {"items": items[:10]}


@router.get("/api/lecturers")
def list_lecturers(
    request: Request,
    q: str = Query(default=""),
    faculty: str = Query(default=""),
    department: str = Query(default=""),
    model_id: str | None = Query(default=None),
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=6, ge=1, le=50),
):
    _require_user(request)
    active_model = _resolve_view_model_id(request, model_id)
    return _store(request).list_lecturers(
        q=q, faculty=faculty, department=department, model_id=active_model, page=page, page_size=page_size
    )


@router.get("/api/lecturers/{lecturer_id}")
def get_lecturer_detail(
    lecturer_id: int,
    request: Request,
    model_id: str | None = Query(default=None),
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=5, ge=1, le=30),
    min_mentions: int = Query(default=1, ge=1, le=20),
):
    _require_user(request)
    active_model = _resolve_view_model_id(request, model_id)
    try:
        return _store(request).lecturer_detail(
            lecturer_id, model_id=active_model, page=page, page_size=page_size, min_mentions=min_mentions
        )
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.patch("/api/lecturers/{lecturer_id}")
def rename_lecturer(lecturer_id: int, req: LecturerRenameRequest, request: Request):
    _require_admin(request)
    try:
        return _store(request).rename_lecturer(lecturer_id, req.name, new_title=req.title)
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
