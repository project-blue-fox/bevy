//! The BRP transport using JSON-RPC over HTTP.
//!
//! Adding the [`RemoteHttpPlugin`] to your [`App`] causes Bevy to accept
//! connections over HTTP (by default, on port 15702) while your app is running.
//!
//! When `bevy_render` is enabled, a second port is available to query the render subapp.
//!
//! Clients are expected to `POST` JSON requests to the root URL; see the `client`
//! example for a trivial example of use.
//!
//! The server only answers requests that a web page in the user's browser cannot forge:
//! - the body must be sent as `Content-Type: application/json`, which browsers do not send
//!   cross-origin without a CORS preflight;
//! - a request with an `Origin` header (every browser `POST`) must come from an origin that the
//!   `Access-Control-Allow-Origin` response header allows (see [`RemoteHttpPlugin::with_headers`]);
//! - while the server listens on a loopback address, the `Host` header must name a loopback
//!   address or `localhost`, so a DNS rebinding page cannot reach it under its own host name.

#![cfg(not(target_family = "wasm"))]

#[cfg(feature = "bevy_render")]
use crate::setup_mailbox_channel;
use crate::{
    error_codes, BrpBatch, BrpError, BrpMessage, BrpRequest, BrpResponse, BrpResult, BrpSender,
};
use anyhow::Result as AnyhowResult;
use async_channel::{Receiver, Sender};
use async_io::Async;
use bevy_app::{App, Plugin, Startup};
use bevy_ecs::resource::Resource;
#[cfg(feature = "bevy_render")]
use bevy_ecs::schedule::IntoScheduleConfigs as _;
use bevy_ecs::system::{Res, ResMut};
use bevy_log::error;
#[cfg(feature = "bevy_render")]
use bevy_render::{RenderApp, RenderStartup};
use bevy_tasks::{futures_lite::StreamExt, IoTaskPool};
use core::{
    convert::Infallible,
    net::{IpAddr, Ipv4Addr},
    pin::Pin,
    task::{Context, Poll},
};
use http_body_util::{BodyExt as _, Full};
use hyper::{
    body::{Body, Bytes, Frame, Incoming},
    header::{self, HeaderName, HeaderValue},
    http::uri::Authority,
    server::conn::http1,
    service, HeaderMap, Method, Request, Response, StatusCode,
};
use serde_json::Value;
use smol_hyper::rt::{FuturesIo, SmolTimer};
use std::{
    collections::HashMap,
    net::{TcpListener, TcpStream},
    sync::{Mutex, PoisonError},
};

/// The default port that Bevy will listen on.
///
/// This value was chosen randomly.
pub const DEFAULT_PORT: u16 = 15702;

/// The default port that Bevy will listen on for the render subapp.
///
/// The render subapp is available for requests if the `bevy_render` feature is enabled.
pub const DEFAULT_RENDER_PORT: u16 = 15703;

/// The default host address that Bevy will use for its server.
pub const DEFAULT_ADDR: IpAddr = IpAddr::V4(Ipv4Addr::new(127, 0, 0, 1));

/// A struct that holds a collection of HTTP headers.
///
/// This struct is used to store a set of HTTP headers as key-value pairs, where the keys are
/// of type [`HeaderName`] and the values are of type [`HeaderValue`].
///
#[derive(Debug, Resource, Clone)]
pub struct Headers {
    headers: HashMap<HeaderName, HeaderValue>,
}

impl Headers {
    /// Create a new instance of `Headers`.
    pub fn new() -> Self {
        Self {
            headers: HashMap::default(),
        }
    }

    /// Insert a key value pair to the `Headers` instance.
    pub fn insert(
        mut self,
        name: impl TryInto<HeaderName>,
        value: impl TryInto<HeaderValue>,
    ) -> Self {
        let Ok(header_name) = name.try_into() else {
            panic!("Invalid header name")
        };
        let Ok(header_value) = value.try_into() else {
            panic!("Invalid header value")
        };
        self.headers.insert(header_name, header_value);
        self
    }
}

impl Default for Headers {
    fn default() -> Self {
        Self::new()
    }
}

/// Add this plugin to your [`App`] to allow remote connections over HTTP to inspect and modify entities.
/// It requires the [`RemotePlugin`](super::RemotePlugin).
///
/// This BRP transport cannot be used when targeting WASM.
///
/// The defaults are:
/// - [`DEFAULT_ADDR`] : 127.0.0.1.
/// - [`DEFAULT_PORT`] : 15702.
/// - [`DEFAULT_RENDER_PORT`] : 15703. (when `bevy_render` is enabled)
///
/// Which requests the server refuses is described in the [module docs](self).
pub struct RemoteHttpPlugin {
    /// The address that Bevy will bind to.
    address: IpAddr,
    /// The port that Bevy will listen on.
    port: u16,
    /// The port that Bevy will listen on for render subapp.
    render_port: u16,
    /// The headers that Bevy will include in its HTTP responses
    headers: Headers,
    /// A listener bound before the app runs, used instead of binding `address` and `port`.
    listener: Mutex<Option<TcpListener>>,
    /// The same for the render subapp.
    render_listener: Mutex<Option<TcpListener>>,
}

impl Default for RemoteHttpPlugin {
    fn default() -> Self {
        Self {
            address: DEFAULT_ADDR,
            port: DEFAULT_PORT,
            render_port: DEFAULT_RENDER_PORT,
            headers: Headers::new(),
            listener: Mutex::new(None),
            render_listener: Mutex::new(None),
        }
    }
}

/// Takes the listener out of the plugin; `build` runs once.
fn take(listener: &Mutex<Option<TcpListener>>) -> HostListener {
    HostListener(
        listener
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take(),
    )
}

impl Plugin for RemoteHttpPlugin {
    fn build(&self, app: &mut App) {
        let listener = take(&self.listener);
        app.insert_resource(HostAddress(listener.address().unwrap_or(self.address)))
            .insert_resource(HostPort(listener.port().unwrap_or(self.port)))
            .insert_resource(HostHeaders(self.headers.clone()))
            .insert_resource(listener)
            .add_systems(Startup, start_http_server);

        #[cfg(feature = "bevy_render")]
        {
            use bevy_ecs::schedule::common_conditions::run_once;

            let Some(render_app) = app.get_sub_app_mut(RenderApp) else {
                return;
            };

            let render_listener = take(&self.render_listener);
            let address = render_listener.address().unwrap_or(self.address);
            let render_port = render_listener.port().unwrap_or(self.render_port);
            render_app
                .insert_resource(HostAddress(address))
                .insert_resource(HostPort(render_port))
                .insert_resource(HostHeaders(self.headers.clone()))
                .insert_resource(render_listener)
                .add_systems(
                    RenderStartup,
                    start_http_server
                        .run_if(run_once)
                        .after(setup_mailbox_channel),
                );
        }
    }
}

impl RemoteHttpPlugin {
    /// Set the IP address that the server will use.
    #[must_use]
    pub fn with_address(mut self, address: impl Into<IpAddr>) -> Self {
        self.address = address.into();
        self
    }
    /// Set the remote port that the server will listen on.
    #[must_use]
    pub fn with_port(mut self, port: u16) -> Self {
        self.port = port;
        self
    }
    /// Set the extra headers that the response will include.
    ///
    /// ////// /// # Example
    ///
    /// ```ignore
    ///
    /// // Create CORS headers
    /// let cors_headers = Headers::new()
    ///        .insert("Access-Control-Allow-Origin", "*")
    ///        .insert("Access-Control-Allow-Headers", "Content-Type");
    ///
    /// // Create the Bevy app and add the RemoteHttpPlugin with CORS headers
    /// fn main() {
    ///     App::new()
    ///     .add_plugins(DefaultPlugins)
    ///     .add_plugins(RemotePlugin::default())
    ///     .add_plugins(RemoteHttpPlugin::default()
    ///         .with_headers(cors_headers))
    ///     .run();
    /// }
    /// ```
    #[must_use]
    pub fn with_headers(mut self, headers: Headers) -> Self {
        self.headers = headers;
        self
    }
    /// Add a single header to the response headers.
    #[must_use]
    pub fn with_header(
        mut self,
        name: impl TryInto<HeaderName>,
        value: impl TryInto<HeaderValue>,
    ) -> Self {
        self.headers = self.headers.insert(name, value);
        self
    }
    /// Serve on a listener that is already bound, instead of binding the address and port when
    /// the app starts. Bind it to port 0 to get a free port that no other process can take before
    /// the server runs; [`HostAddress`] and [`HostPort`] then report the bound address.
    #[must_use]
    pub fn with_listener(self, listener: TcpListener) -> Self {
        *self.listener.lock().unwrap_or_else(PoisonError::into_inner) = Some(listener);
        self
    }
    /// The same as [`Self::with_listener`] for the render subapp's server. It is unused without
    /// the `bevy_render` feature or a render subapp.
    #[must_use]
    pub fn with_render_listener(self, listener: TcpListener) -> Self {
        *self
            .render_listener
            .lock()
            .unwrap_or_else(PoisonError::into_inner) = Some(listener);
        self
    }
}

/// A resource containing the IP address that Bevy will host on.
///
/// Currently, changing this while the application is running has no effect; this merely
/// reflects the IP address that is set during the setup of the [`RemoteHttpPlugin`].
#[derive(Debug, Resource)]
pub struct HostAddress(pub IpAddr);

/// A resource containing the port number that Bevy will listen on.
///
/// Currently, changing this while the application is running has no effect; this merely
/// reflects the host that is set during the setup of the [`RemoteHttpPlugin`].
#[derive(Debug, Resource)]
pub struct HostPort(pub u16);

/// A resource containing the headers that Bevy will include in its HTTP responses.
///
#[derive(Debug, Resource)]
struct HostHeaders(pub Headers);

/// The listener given with [`RemoteHttpPlugin::with_listener`], until the server takes it.
#[derive(Debug, Resource)]
struct HostListener(Option<TcpListener>);

impl HostListener {
    fn address(&self) -> Option<IpAddr> {
        self.0.as_ref()?.local_addr().ok().map(|a| a.ip())
    }

    fn port(&self) -> Option<u16> {
        self.0.as_ref()?.local_addr().ok().map(|a| a.port())
    }
}

/// What an admitted request asks for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Admit {
    /// A JSON-RPC request or batch.
    Request,
    /// A CORS preflight from an allowed origin.
    Preflight,
}

/// Why a request was refused, answered with this status before the app sees it.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Refusal {
    status: StatusCode,
    message: &'static str,
}

impl Refusal {
    fn new(status: StatusCode, message: &'static str) -> Self {
        Self { status, message }
    }
}

/// Browser origins that may call the server.
#[derive(Debug, Clone)]
enum AllowedOrigins {
    None,
    Any,
    Exactly(HeaderValue),
}

/// Which requests the server answers (see the module docs).
#[derive(Debug, Clone)]
struct RequestPolicy {
    /// The server listens on loopback, so only loopback names may appear in `Host`.
    loopback: bool,
    /// From the `Access-Control-Allow-Origin` response header, if one is set.
    origins: AllowedOrigins,
}

impl RequestPolicy {
    fn new(address: IpAddr, headers: &Headers) -> Self {
        let origins = match headers.headers.get(&header::ACCESS_CONTROL_ALLOW_ORIGIN) {
            None => AllowedOrigins::None,
            Some(value) if value == "*" => AllowedOrigins::Any,
            Some(value) => AllowedOrigins::Exactly(value.clone()),
        };
        Self {
            loopback: address.is_loopback(),
            origins,
        }
    }

    fn check(&self, method: &Method, headers: &HeaderMap) -> Result<Admit, Refusal> {
        if self.loopback
            && let Some(host) = headers.get(header::HOST)
            && !names_loopback(host)
        {
            return Err(Refusal::new(
                StatusCode::FORBIDDEN,
                "Host header does not name a local address",
            ));
        }
        if let Some(origin) = headers.get(header::ORIGIN) {
            let allowed = match &self.origins {
                AllowedOrigins::None => false,
                AllowedOrigins::Any => true,
                AllowedOrigins::Exactly(allowed) => origin == allowed,
            };
            if !allowed {
                return Err(Refusal::new(StatusCode::FORBIDDEN, "Origin is not allowed"));
            }
        }
        if method == Method::OPTIONS {
            return Ok(Admit::Preflight);
        }
        if method != Method::POST {
            return Err(Refusal::new(
                StatusCode::METHOD_NOT_ALLOWED,
                "Only POST is supported",
            ));
        }
        let json = headers
            .get(header::CONTENT_TYPE)
            .and_then(|value| value.to_str().ok())
            .and_then(|value| value.split(';').next())
            .is_some_and(|mime| mime.trim().eq_ignore_ascii_case("application/json"));
        if !json {
            return Err(Refusal::new(
                StatusCode::UNSUPPORTED_MEDIA_TYPE,
                "Content-Type must be application/json",
            ));
        }
        Ok(Admit::Request)
    }
}

/// Whether a `Host` header names `localhost` or a loopback address, with or without a port.
fn names_loopback(host: &HeaderValue) -> bool {
    let Some(authority) = host.to_str().ok().and_then(|h| h.parse::<Authority>().ok()) else {
        return false;
    };
    let name = authority.host();
    name.eq_ignore_ascii_case("localhost")
        || name
            .trim_start_matches('[')
            .trim_end_matches(']')
            .parse::<IpAddr>()
            .is_ok_and(|ip| ip.is_loopback())
}

/// A system that starts up the Bevy Remote Protocol HTTP server.
fn start_http_server(
    request_sender: Res<BrpSender>,
    address: Res<HostAddress>,
    remote_port: Res<HostPort>,
    headers: Res<HostHeaders>,
    mut listener: ResMut<HostListener>,
) {
    let (address, port) = (address.0, remote_port.0);
    let listener = listener.0.take();
    let policy = RequestPolicy::new(address, &headers.0);
    let request_sender = request_sender.clone();
    let headers = headers.0.clone();
    IoTaskPool::get()
        .spawn(async move {
            if let Err(err) =
                server_main(listener, address, port, request_sender, headers, policy).await
            {
                error!("Bevy Remote Protocol server on {address}:{port} stopped: {err}");
            }
        })
        .detach();
}

/// The Bevy Remote Protocol server main loop.
async fn server_main(
    listener: Option<TcpListener>,
    address: IpAddr,
    port: u16,
    request_sender: Sender<BrpMessage>,
    headers: Headers,
    policy: RequestPolicy,
) -> AnyhowResult<()> {
    let listener = match listener {
        Some(listener) => Async::new(listener)?,
        None => Async::<TcpListener>::bind((address, port))?,
    };
    listen(listener, &request_sender, &headers, &policy).await
}

async fn listen(
    listener: Async<TcpListener>,
    request_sender: &Sender<BrpMessage>,
    headers: &Headers,
    policy: &RequestPolicy,
) -> AnyhowResult<()> {
    loop {
        let (client, _) = listener.accept().await?;

        let request_sender = request_sender.clone();
        let headers = headers.clone();
        let policy = policy.clone();
        IoTaskPool::get()
            .spawn(async move {
                let _ = handle_client(client, request_sender, headers, policy).await;
            })
            .detach();
    }
}

async fn handle_client(
    client: Async<TcpStream>,
    request_sender: Sender<BrpMessage>,
    headers: Headers,
    policy: RequestPolicy,
) -> AnyhowResult<()> {
    http1::Builder::new()
        .timer(SmolTimer::new())
        .serve_connection(
            FuturesIo::new(client),
            service::service_fn(|request| {
                process_request(request, &request_sender, &headers, &policy)
            }),
        )
        .await?;

    Ok(())
}

/// Answers one HTTP request: refused ones and CORS preflights here, the rest by the app.
async fn process_request(
    request: Request<Incoming>,
    request_sender: &Sender<BrpMessage>,
    headers: &Headers,
    policy: &RequestPolicy,
) -> AnyhowResult<Response<BrpHttpBody>> {
    let mut response = match policy.check(request.method(), request.headers()) {
        Ok(Admit::Request) => process_request_batch(request, request_sender).await?,
        Ok(Admit::Preflight) => {
            let mut response = Response::new(BrpHttpBody::Complete(Full::default()));
            *response.status_mut() = StatusCode::NO_CONTENT;
            response
        }
        Err(refusal) => {
            let error = BrpResponse::new(
                None,
                Err(BrpError {
                    code: error_codes::INVALID_REQUEST,
                    message: refusal.message.to_string(),
                    data: None,
                }),
            );
            let body = Full::new(Bytes::from(serde_json::to_vec(&error)?));
            let mut response = Response::new(BrpHttpBody::Complete(body));
            *response.status_mut() = refusal.status;
            response.headers_mut().insert(
                header::CONTENT_TYPE,
                HeaderValue::from_static("application/json"),
            );
            response
        }
    };
    for (key, value) in &headers.headers {
        response.headers_mut().insert(key, value.clone());
    }
    Ok(response)
}

/// A helper function for the Bevy Remote Protocol server that handles a batch
/// of requests coming from a client.
async fn process_request_batch(
    request: Request<Incoming>,
    request_sender: &Sender<BrpMessage>,
) -> AnyhowResult<Response<BrpHttpBody>> {
    let batch_bytes = request.into_body().collect().await?.to_bytes();
    let batch: Result<BrpBatch, _> = serde_json::from_slice(&batch_bytes);

    let result = match batch {
        Ok(BrpBatch::Single(request)) => {
            let response = process_single_request(request, request_sender).await?;
            match response {
                BrpHttpResponse::Complete(res) => {
                    BrpHttpResponse::Complete(serde_json::to_string(&res)?)
                }
                BrpHttpResponse::Stream(stream) => BrpHttpResponse::Stream(stream),
            }
        }
        Ok(BrpBatch::Batch(requests)) => {
            let mut responses = Vec::new();

            for request in requests {
                let response = process_single_request(request, request_sender).await?;
                match response {
                    BrpHttpResponse::Complete(res) => responses.push(res),
                    BrpHttpResponse::Stream(BrpStream { id, .. }) => {
                        responses.push(BrpResponse::new(
                            id,
                            Err(BrpError {
                                code: error_codes::INVALID_REQUEST,
                                message: "Streaming can not be used in batch requests".to_string(),
                                data: None,
                            }),
                        ));
                    }
                }
            }

            BrpHttpResponse::Complete(serde_json::to_string(&responses)?)
        }
        Err(err) => {
            let err = BrpResponse::new(
                None,
                Err(BrpError {
                    code: error_codes::INVALID_REQUEST,
                    message: err.to_string(),
                    data: None,
                }),
            );

            BrpHttpResponse::Complete(serde_json::to_string(&err)?)
        }
    };

    let response = match result {
        BrpHttpResponse::Complete(serialized) => {
            let mut response = Response::new(BrpHttpBody::Complete(Full::new(Bytes::from(
                serialized.as_bytes().to_owned(),
            ))));
            response.headers_mut().insert(
                header::CONTENT_TYPE,
                HeaderValue::from_static("application/json"),
            );
            response
        }
        BrpHttpResponse::Stream(stream) => {
            let mut response = Response::new(BrpHttpBody::Stream(stream));
            response.headers_mut().insert(
                header::CONTENT_TYPE,
                HeaderValue::from_static("text/event-stream"),
            );
            response
        }
    };
    Ok(response)
}

/// A helper function for the Bevy Remote Protocol server that processes a single
/// request coming from a client.
async fn process_single_request(
    request: Value,
    request_sender: &Sender<BrpMessage>,
) -> AnyhowResult<BrpHttpResponse<BrpResponse, BrpStream>> {
    // Reach in and get the request ID early so that we can report it even when parsing fails.
    let id = request.as_object().and_then(|map| map.get("id")).cloned();

    let request: BrpRequest = match serde_json::from_value(request) {
        Ok(v) => v,
        Err(err) => {
            return Ok(BrpHttpResponse::Complete(BrpResponse::new(
                id,
                Err(BrpError {
                    code: error_codes::INVALID_REQUEST,
                    message: err.to_string(),
                    data: None,
                }),
            )));
        }
    };

    let watch = request.method.contains("+watch");
    let size = if watch { 8 } else { 1 };
    let (result_sender, result_receiver) = async_channel::bounded(size);

    let _ = request_sender
        .send(BrpMessage {
            method: request.method,
            params: request.params,
            sender: result_sender,
        })
        .await;

    if watch {
        Ok(BrpHttpResponse::Stream(BrpStream {
            id: request.id,
            rx: Box::pin(result_receiver),
        }))
    } else {
        let result = result_receiver.recv().await?;
        Ok(BrpHttpResponse::Complete(BrpResponse::new(
            request.id, result,
        )))
    }
}

struct BrpStream {
    id: Option<Value>,
    rx: Pin<Box<Receiver<BrpResult>>>,
}

impl Body for BrpStream {
    type Data = Bytes;
    type Error = Infallible;

    fn poll_frame(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Result<Frame<Self::Data>, Self::Error>>> {
        match self.as_mut().rx.poll_next(cx) {
            Poll::Ready(result) => match result {
                Some(result) => {
                    let response = BrpResponse::new(self.id.clone(), result);
                    let serialized = serde_json::to_string(&response).unwrap();
                    let bytes =
                        Bytes::from(format!("data: {serialized}\n\n").as_bytes().to_owned());
                    let frame = Frame::data(bytes);
                    Poll::Ready(Some(Ok(frame)))
                }
                None => Poll::Ready(None),
            },
            Poll::Pending => Poll::Pending,
        }
    }

    fn is_end_stream(&self) -> bool {
        self.rx.is_closed()
    }
}

enum BrpHttpResponse<C, S> {
    Complete(C),
    Stream(S),
}

enum BrpHttpBody {
    Complete(Full<Bytes>),
    Stream(BrpStream),
}

impl Body for BrpHttpBody {
    type Data = Bytes;
    type Error = Infallible;

    fn poll_frame(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Result<Frame<Self::Data>, Self::Error>>> {
        match &mut *self.get_mut() {
            BrpHttpBody::Complete(body) => Body::poll_frame(Pin::new(body), cx),
            BrpHttpBody::Stream(body) => Body::poll_frame(Pin::new(body), cx),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use hyper::{header, HeaderMap, Method, StatusCode};

    fn headers(pairs: &[(HeaderName, &str)]) -> HeaderMap {
        let mut map = HeaderMap::new();
        for (name, value) in pairs {
            map.insert(name.clone(), HeaderValue::from_str(value).unwrap());
        }
        map
    }

    fn json_post(host: &str) -> HeaderMap {
        headers(&[
            (header::HOST, host),
            (header::CONTENT_TYPE, "application/json"),
        ])
    }

    fn loopback() -> RequestPolicy {
        RequestPolicy::new(DEFAULT_ADDR, &Headers::new())
    }

    #[test]
    fn local_clients_are_admitted() {
        let policy = loopback();
        for host in [
            "127.0.0.1:15702",
            "localhost:15702",
            "LOCALHOST",
            "[::1]:15702",
            "127.0.0.1",
        ] {
            assert_eq!(
                policy.check(&Method::POST, &json_post(host)),
                Ok(Admit::Request),
                "{host}"
            );
        }
        let charset = headers(&[(header::CONTENT_TYPE, "Application/JSON; charset=utf-8")]);
        assert_eq!(policy.check(&Method::POST, &charset), Ok(Admit::Request));
    }

    #[test]
    fn a_rebound_host_name_is_refused() {
        let refused = loopback().check(&Method::POST, &json_post("attacker.example:15702"));
        assert_eq!(refused.unwrap_err().status, StatusCode::FORBIDDEN);
        let refused = loopback().check(&Method::POST, &json_post("127.0.0.1.attacker.example"));
        assert_eq!(refused.unwrap_err().status, StatusCode::FORBIDDEN);
    }

    #[test]
    fn any_host_name_is_admitted_off_loopback() {
        let policy = RequestPolicy::new(IpAddr::V4(Ipv4Addr::UNSPECIFIED), &Headers::new());
        assert_eq!(
            policy.check(&Method::POST, &json_post("game.lan:15702")),
            Ok(Admit::Request)
        );
    }

    #[test]
    fn browser_origins_are_refused_without_cors() {
        let mut request = json_post("127.0.0.1:15702");
        request.insert(
            header::ORIGIN,
            HeaderValue::from_static("https://attacker.example"),
        );
        let refused = loopback().check(&Method::POST, &request);
        assert_eq!(refused.unwrap_err().status, StatusCode::FORBIDDEN);
        request.insert(header::ORIGIN, HeaderValue::from_static("null"));
        let refused = loopback().check(&Method::POST, &request);
        assert_eq!(refused.unwrap_err().status, StatusCode::FORBIDDEN);
    }

    #[test]
    fn cors_headers_decide_the_allowed_origins() {
        let mut request = json_post("127.0.0.1:15702");
        request.insert(
            header::ORIGIN,
            HeaderValue::from_static("http://localhost:3000"),
        );
        let any = Headers::new().insert("Access-Control-Allow-Origin", "*");
        let any = RequestPolicy::new(DEFAULT_ADDR, &any);
        assert_eq!(any.check(&Method::POST, &request), Ok(Admit::Request));
        assert_eq!(any.check(&Method::OPTIONS, &request), Ok(Admit::Preflight));
        let one = Headers::new().insert("Access-Control-Allow-Origin", "http://localhost:3000");
        let one = RequestPolicy::new(DEFAULT_ADDR, &one);
        assert_eq!(one.check(&Method::POST, &request), Ok(Admit::Request));
        request.insert(
            header::ORIGIN,
            HeaderValue::from_static("http://localhost:4000"),
        );
        assert_eq!(
            one.check(&Method::POST, &request).unwrap_err().status,
            StatusCode::FORBIDDEN
        );
    }

    #[test]
    fn only_json_posts_reach_the_app() {
        let policy = loopback();
        for content_type in [
            "text/plain",
            "application/x-www-form-urlencoded",
            "multipart/form-data",
        ] {
            let request = headers(&[(header::CONTENT_TYPE, content_type)]);
            let refused = policy.check(&Method::POST, &request).unwrap_err();
            assert_eq!(
                refused.status,
                StatusCode::UNSUPPORTED_MEDIA_TYPE,
                "{content_type}"
            );
        }
        let refused = policy.check(&Method::POST, &HeaderMap::new()).unwrap_err();
        assert_eq!(refused.status, StatusCode::UNSUPPORTED_MEDIA_TYPE);
        let refused = policy
            .check(&Method::GET, &json_post("127.0.0.1"))
            .unwrap_err();
        assert_eq!(refused.status, StatusCode::METHOD_NOT_ALLOWED);
    }
}
